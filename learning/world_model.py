"""Latent world model, history encoder, and the depth planner.

All models work on the latents of the frozen, shared image encoder (learning/models.py), normalized
with the training-set mean and standard deviation.

HistoryEncoder   past wipes (d_k, z_before_k, z_after_k, r_k), k < t, from earlier stains of the same table
                 too -> h. r_k is the removed fraction read from the two images with the frozen decoder
                 (vision only, not the simulator's value). Permutation-invariant: per-wipe embeddings are
                 averaged, plus the number of wipes.
LatentWorldModel (z_t, d, [h]) -> predicted z_{t+1}, as z_t + a learned residual, and an outcome head
                 that predicts the removed fraction r of the wipe directly.
plan_depth       evaluates candidate depths with the world model and picks the best
                 J = r_hat - LAMBDA_FORCE * nominal_force(d), excluding predicted-unsafe depths.

Why an outcome head. While tau is still uncertain, the outcome of a wipe is close to all-or-nothing:
the stain either comes off or it does not. A deterministic latent model trained to predict the next
latent predicts one average next state, and the removal read from that average image is not the
expected removal. The planner needs exactly the expected removal E[r | z, d, h] (J is linear in r), and
that is what a head trained with a proper scoring rule on r learns. planner="decode" keeps the old
behaviour (read r_hat from the decoded predicted latent) for comparison.
"""
import numpy as np
import torch
import torch.nn as nn

from env.task import DEPTH_RANGE, LAMBDA_FORCE, MAX_WIPES_PER_STAIN, N_STAINS, nominal_force, predicted_unsafe
from learning.models import LATENT_DIM

HMAX = N_STAINS * MAX_WIPES_PER_STAIN               # longest possible history
DEPTH_GRID = np.round(np.arange(0.0005, DEPTH_RANGE[1] + 1e-9, 0.0005), 4)   # planner candidates (m)
READ_THRESHOLD = 0.05                               # same as scripts/train_encoder.py


def mlp(n_in, n_out, width=256, layers=3):
    mods, n = [], n_in
    for _ in range(layers - 1):
        mods += [nn.Linear(n, width), nn.SiLU()]
        n = width
    mods.append(nn.Linear(n, n_out))
    return nn.Sequential(*mods)


def depth_feature(d_m: torch.Tensor) -> torch.Tensor:
    """Depth (m) -> features: the depth in units of 3 cm and its calibrated force in units of 20 N."""
    return torch.cat([d_m / 0.03, nominal_force(d_m) / 20.0], dim=-1)


class HistoryEncoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, dim=128):
        super().__init__()
        self.phi = mlp(3 + 3 * latent_dim, dim, width=256, layers=3)
        self.out_dim = dim + 1

    def forward(self, d, zb, za, r, mask):
        """d, r (B, H, 1); zb, za (B, H, latent); mask (B, H). Returns (B, out_dim)."""
        x = torch.cat([depth_feature(d), r, zb, za, za - zb], dim=-1)
        e = self.phi(x) * mask[..., None]
        n = mask.sum(1, keepdim=True)
        return torch.cat([e.sum(1) / n.clamp(min=1), n / HMAX], dim=1)


class LatentWorldModel(nn.Module):
    def __init__(self, history: bool, latent_dim=LATENT_DIM):
        super().__init__()
        self.history = history
        self.henc = HistoryEncoder(latent_dim) if history else None
        n_in = latent_dim + 2 + (self.henc.out_dim if history else 0)
        self.net = mlp(n_in, latent_dim, width=512, layers=4)
        self.r_head = mlp(n_in, 1, width=256, layers=3)

    def encode_history(self, hist):
        return self.henc(hist["d"], hist["zb"], hist["za"], hist["r"], hist["mask"]) if self.history else None

    def _inputs(self, z, d, h):
        return torch.cat([z, depth_feature(d)] + ([h] if self.history else []), dim=1)

    def forward(self, z, d, h=None):
        """z (B, latent) normalized; d (B, 1) m; h (B, out_dim) or None. Returns predicted next z (normalized)."""
        return z + self.net(self._inputs(z, d, h))

    def removal_logit(self, z, d, h=None):
        """Outcome head: logit of the expected removed fraction of the wipe, (B,)."""
        return self.r_head(self._inputs(z, d, h))[:, 0]


def stain_amount(mask_probs: torch.Tensor) -> torch.Tensor:
    """Stain amount in decoded masks (B, H, W), ignoring faint values."""
    return torch.where(mask_probs > READ_THRESHOLD, mask_probs, torch.zeros_like(mask_probs)).sum(dim=(1, 2))


@torch.no_grad()
def predict_removal_grid(wm: LatentWorldModel, decoder, z_norm: torch.Tensor, stats, hist=None,
                         planner: str = "head") -> np.ndarray:
    """Predicted removed fraction for every depth of DEPTH_GRID from one state (z_norm (1, latent))."""
    device = z_norm.device
    n = len(DEPTH_GRID)
    d = torch.tensor(DEPTH_GRID, dtype=torch.float32, device=device)[:, None]
    h = wm.encode_history(hist) if wm.history else None
    zs, hs = z_norm.expand(n, -1), (None if h is None else h.expand(n, -1))
    if planner == "head":
        return torch.sigmoid(wm.removal_logit(zs, d, hs)).cpu().numpy()
    z_next = wm(zs, d, hs)
    now = stain_amount(torch.sigmoid(decoder(stats.denorm(z_norm))))
    after = stain_amount(torch.sigmoid(decoder(stats.denorm(z_next))))
    return (1.0 - after / now.clamp(min=1e-6)).clamp(0, 1).cpu().numpy()


@torch.no_grad()
def plan_depth(wm: LatentWorldModel, decoder, z_norm: torch.Tensor, stats, hist=None,
               planner: str = "head") -> tuple[float, dict]:
    """Best depth for one state. z_norm (1, latent); hist: dict of (1, HMAX, ...) tensors or None.

    Returns the depth (m) and the predicted removal / objective on the whole grid.
    """
    r_hat = predict_removal_grid(wm, decoder, z_norm, stats, hist, planner)
    J = r_hat - LAMBDA_FORCE * nominal_force(DEPTH_GRID)
    J[predicted_unsafe(DEPTH_GRID)] = -np.inf
    k = int(np.argmax(J))
    return float(DEPTH_GRID[k]), {"r_hat": r_hat, "J": J}


class LatentStats:
    """Mean / std normalization of encoder latents (computed on training frames)."""
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean, self.std = mean, std

    def norm(self, z):
        return (z - self.mean) / self.std

    def denorm(self, z):
        return z * self.std + self.mean


@torch.no_grad()
def read_removal(decoder, stats, z_before_norm: torch.Tensor, z_after_norm: torch.Tensor) -> torch.Tensor:
    """Removed fraction read from two (normalized) latents through the frozen decoder: vision only."""
    now = stain_amount(torch.sigmoid(decoder(stats.denorm(z_before_norm))))
    after = stain_amount(torch.sigmoid(decoder(stats.denorm(z_after_norm))))
    return (1.0 - after / now.clamp(min=1e-6)).clamp(0, 1)
