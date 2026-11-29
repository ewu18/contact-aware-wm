"""Latent world model, history encoder, and the depth planner.

All models work on the latents of the frozen, shared image encoder (learning/models.py), normalized
with the training-set mean and standard deviation.

HistoryEncoder   past wipes (d_k, z_before_k, z_after_k, r_k), k < t, from earlier stains of the same table
                 too -> h. r_k is the removed fraction read from the two images with the frozen decoder
                 (vision only, not the simulator's value). Permutation-invariant: per-wipe embeddings are
                 averaged, plus the number of wipes.
LatentWorldModel (z_t, d, [h]) -> predicted z_{t+1}, as z_t + a learned residual, and an outcome head
                 that predicts the removed fraction r of the wipe directly (see below).
plan_depth       evaluates candidate depths with the world model and picks the best
                 J = r_hat - LAMBDA_FORCE * nominal_force(d), excluding predicted-unsafe depths.

Why an outcome head. While tau is still uncertain, the outcome of a wipe is close to all-or-nothing:
the stain either comes off or it does not. A deterministic latent model trained to predict the next
latent predicts one average next state, and the removal read from that average image is not the
expected removal. The planner needs exactly the expected removal E[r | z, d, h] (J is linear in r), and
that is what a head trained with a proper scoring rule on r learns. planner="decode" keeps the old
behaviour (read r_hat from the decoded predicted latent) for comparison.

Why a "required depth" head. Once the history pins tau down, the removal is a steep step in depth
(0.1 cm decides between "nothing" and "clean"). A plain MLP of (z, d, h) smooths the step and
overestimates the removal just below it, so the planner picks too shallow (scripts/check_calibration.py).
The head therefore predicts, from (z, h) only, a categorical distribution over the depth this wipe
needs, on bins aligned with the planner grid (plus one bin for "deeper than the range"); the predicted
removal at depth d is the probability that the needed depth is at most d (its CDF). This is monotone in d
by construction (pressing harder never removes less), represents a sharp step exactly when the model is
sure, and spreads like a posterior when it is not. It is trained on the same targets (no tau).

What the outcome head sees. By default it sees the history only, not the current latent. The current
image says nothing about tau (by design), and the removed fraction of a wipe does not depend on what the
stain looks like. Every training stain belongs to a single table, so a head that sees the current latent
can memorize the training tables' tau from their stain shapes and then gives confident, arbitrary beliefs
on new stains (planned first depth spread +-0.43 cm over states that all call for the same 2.10 cm).
Without history (model C) the head is then one learned distribution: the prior. head_sees_latent=True
restores the latent input for the ablation.
"""
import numpy as np
import torch
import torch.nn as nn

from env.task import DEPTH_RANGE, LAMBDA_FORCE, MAX_WIPES_PER_STAIN, N_STAINS, nominal_force, predicted_unsafe
from learning.models import LATENT_DIM

HMAX = N_STAINS * MAX_WIPES_PER_STAIN               # longest possible history
DEPTH_GRID = np.round(np.arange(0.0005, DEPTH_RANGE[1] + 1e-9, 0.0005), 4)   # planner candidates (m)
READ_THRESHOLD = 0.05                               # same as scripts/train_encoder.py
# Required-depth bins of the outcome head: bin k < G ends at DEPTH_GRID[k]; the last bin is "deeper".
STEP = float(DEPTH_GRID[1] - DEPTH_GRID[0])
BIN_CENTERS = np.append(DEPTH_GRID - STEP / 2, DEPTH_GRID[-1] + STEP)
N_BINS = len(BIN_CENTERS)
STEP_SOFTNESS = STEP / 10                            # soft step so the CDF is defined at any depth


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
    def __init__(self, history: bool, latent_dim=LATENT_DIM, head_sees_latent: bool = False):
        super().__init__()
        self.history = history
        self.head_sees_latent = head_sees_latent
        self.henc = HistoryEncoder(latent_dim) if history else None
        n_in = latent_dim + 2 + (self.henc.out_dim if history else 0)
        self.net = mlp(n_in, latent_dim, width=512, layers=4)
        n_head = 1 + (latent_dim if head_sees_latent else 0) + (self.henc.out_dim if history else 0)
        self.r_head = mlp(n_head, N_BINS, width=256, layers=3)       # ([z], [h]) -> required-depth logits
        self.register_buffer("bin_centers", torch.tensor(BIN_CENTERS, dtype=torch.float32))

    def encode_history(self, hist):
        return self.henc(hist["d"], hist["zb"], hist["za"], hist["r"], hist["mask"]) if self.history else None

    def _inputs(self, z, d, h):
        return torch.cat([z, depth_feature(d)] + ([h] if self.history else []), dim=1)

    def forward(self, z, d, h=None):
        """z (B, latent) normalized; d (B, 1) m; h (B, out_dim) or None. Returns predicted next z (normalized)."""
        return z + self.net(self._inputs(z, d, h))

    def required_depth_probs(self, z, h=None):
        """Outcome head: distribution over the depth this wipe needs, (B, N_BINS)."""
        x = torch.cat([torch.ones_like(z[:, :1])] + ([z] if self.head_sees_latent else [])
                      + ([h] if self.history else []), dim=1)
        return torch.softmax(self.r_head(x), dim=1)

    def removal_prob(self, z, d, h=None):
        """Expected removed fraction of a wipe at depth d (B, 1): P(needed depth <= d), (B,)."""
        steps = torch.sigmoid((d - self.bin_centers[None, :]) / STEP_SOFTNESS)     # (B, N_BINS)
        return (self.required_depth_probs(z, h) * steps).sum(1).clamp(1e-6, 1 - 1e-6)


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
        return wm.removal_prob(zs, d, hs).cpu().numpy()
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
