"""Spatial world model: action-conditioned prediction of the next latent map, a spatial memory of past
wipes, and a per-patch planner that reads the predicted next frame.

Everything lives on the 32 x 32 latent grid of the frozen spatial encoder (learning/patch_models.py),
normalized per channel with training-set statistics. The camera is fixed, so a cell is a place on
the table.

action_planes      the 18 depths drawn as an image on the latent grid: each cell gets the depth of
                   the patch it lies in (plus a "wiped" flag and Fourier features of the depth, so
                   that a convolution can represent the sharp step "deep enough / not deep enough").
MemoryEncoder      history of wipes -> memory map. Every past wipe (latent before, latent after, its
                   action planes) is turned into an evidence map by the same small network ("here 1.5
                   cm was not enough"); the evidence maps are pooled over the wipes per cell (mean and
                   max, so the order does not matter) and passed through a network with a receptive
                   field over the whole table, so that evidence at one place can inform the rest of
                   its region. The history spans all spills of the table.
ScalarMemoryEncoder  ablation ("Ds"): the history of a wipe is only its 18 depths and ONE number, the
                   fraction of the spill it removed (read from the two images). The pooled vector is
                   broadcast over the grid, so this memory knows how much came off but not where.
                   It is what the one-dimensional task's models used.
SpatialWorldModel  (latent now, action planes, [memory map]) -> latent after the wipe, as a residual.
                   The frozen decoder turns it into the predicted stain mask: the predicted next
                   frame. Trained with a per-pixel cross-entropy on that mask, its value at a pixel
                   is the expected stain left there, so sums over a patch are expected amounts even
                   while the model is unsure whether the stain will come off.
plan_action        for every patch and every candidate depth, reads from the predicted next frame how
                   much of the patch's stain a stroke at that depth would remove, and picks the depth
                   that maximizes removed share - lambda * force / n_patches (0 = skip). This is the
                   oracle's rule (env/patch_task.py) with the model's prediction in place of the true
                   physics and tau. Patches that are not neighbours (not even diagonally) cannot
                   touch each other's cells, so they are evaluated in the same forward pass: 4 passes
                   per depth instead of 18.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from env.patch_task import DEPTH_GRID, MAX_WIPES_PER_SPILL
from env.task import DEPTH_RANGE, LAMBDA_FORCE, N_STAINS, nominal_force, predicted_unsafe
from learning.patch_models import LATENT_CHANNELS, SpatialDecoder, SpatialEncoder, conv, read_mask, up

HMAX = N_STAINS * MAX_WIPES_PER_SPILL          # longest possible history
FREQS = (1.0, 2.0, 4.0, 8.0)
ACTION_CHANNELS = 2 + 2 * len(FREQS)
MEMORY_CHANNELS = 32


class LatentMapStats:
    """Per-channel mean / std normalization of latent maps (computed on training frames)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean, self.std = mean.view(1, -1, 1, 1), std.view(1, -1, 1, 1)

    def norm(self, z):
        return (z - self.mean) / self.std

    def denorm(self, z):
        return z * self.std + self.mean


def latent_layout(patch_image: np.ndarray) -> np.ndarray:
    """Patch of every latent cell (the pixel at the middle of its 4 x 4 block); -1 outside the workspace."""
    return patch_image[2::4, 2::4].astype(np.int64)


def action_planes(action: torch.Tensor, layout: torch.Tensor) -> torch.Tensor:
    """action (B, K) depths in m; layout (S, S) long, -1 outside. Returns (B, ACTION_CHANNELS, S, S)."""
    inside = (layout >= 0).to(action.dtype)
    depth = action[:, layout.clamp(min=0)] * inside                       # (B, S, S)
    x = depth / DEPTH_RANGE[1]
    wiped = (depth > 0).to(action.dtype)
    planes = [x, wiped]
    for f in FREQS:
        planes += [torch.sin(2 * math.pi * f * x) * wiped, torch.cos(2 * math.pi * f * x) * wiped]
    return torch.stack(planes, dim=1)


class MemoryEncoder(nn.Module):
    def __init__(self, channels: int = LATENT_CHANNELS, width: int = 64, out: int = MEMORY_CHANNELS):
        super().__init__()
        self.evidence = nn.Sequential(conv(2 * channels + ACTION_CHANNELS, width), conv(width, width), conv(width, out))
        self.inp = conv(2 * out + 1, width)
        self.down1 = conv(width, 96, 3, stride=2)        # 16 x 16
        self.down2 = conv(96, 128, 3, stride=2)          # 8 x 8
        self.mid = nn.Sequential(conv(128, 128), conv(128, 128))
        self.up2 = up(128, 96)                           # 16 x 16
        self.up1 = up(96 + 96, width)                    # 32 x 32
        self.out = nn.Sequential(conv(2 * width, width), nn.Conv2d(width, out, 1))

    def forward(self, zb: torch.Tensor, za: torch.Tensor, act: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """zb, za (B, H, C, S, S) normalized latents before / after each past wipe; act (B, H, A, S, S) its
        action planes; valid (B, H) 1 for real wipes, 0 for padding. Returns the memory map (B, M, S, S)."""
        b, h = valid.shape
        s = zb.shape[-1]
        e = self.evidence(torch.cat([zb, za, act], dim=2).flatten(0, 1)).view(b, h, -1, s, s)
        v = valid[:, :, None, None, None]
        n = valid.sum(1)
        mean = (e * v).sum(1) / n.clamp(min=1)[:, None, None, None]
        peak = (e * v - (1 - v) * 1e4).max(dim=1).values * (n > 0)[:, None, None, None]
        count = (n / HMAX)[:, None, None, None].expand(b, 1, s, s)
        x0 = self.inp(torch.cat([mean, peak, count], dim=1))
        x1 = self.down1(x0)
        x2 = self.mid(self.down2(x1))
        y0 = self.up1(torch.cat([self.up2(x2), x1], dim=1))
        return self.out(torch.cat([y0, x0], dim=1))


class ScalarMemoryEncoder(nn.Module):
    def __init__(self, n_patches: int, width: int = 128, out: int = MEMORY_CHANNELS):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(2 * n_patches + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.rho = nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, out))

    def forward(self, action: torch.Tensor, r: torch.Tensor, valid: torch.Tensor, size: int) -> torch.Tensor:
        """action (B, H, K) depths in m; r (B, H, 1) removed fraction of the spill; valid (B, H).
        Returns a memory map (B, M, size, size) that is the same vector at every cell."""
        e = self.phi(torch.cat([action / DEPTH_RANGE[1], (action > 0).to(action.dtype), r], dim=-1))
        v = valid[..., None]
        n = valid.sum(1, keepdim=True)
        mean = (e * v).sum(1) / n.clamp(min=1)
        peak = (e * v - (1 - v) * 1e4).max(dim=1).values * (n > 0)
        vec = self.rho(torch.cat([mean, peak, n / HMAX], dim=1))
        return vec[:, :, None, None].expand(-1, -1, size, size)


def history_mode(history) -> str | None:
    """None / False: no history; True or "image": spatial memory; "scalar": the scalar-outcome ablation."""
    if history in (None, False, "none"):
        return None
    return "image" if history is True else str(history)


class SpatialWorldModel(nn.Module):
    def __init__(self, history, channels: int = LATENT_CHANNELS, width: int = 64, n_patches: int = 18):
        super().__init__()
        self.mode = history_mode(history)
        self.history = self.mode is not None
        self.memory = {None: lambda: None, "image": lambda: MemoryEncoder(channels),
                       "scalar": lambda: ScalarMemoryEncoder(n_patches)}[self.mode]()
        n_in = channels + ACTION_CHANNELS + (MEMORY_CHANNELS if self.history else 0)
        self.inp = nn.Sequential(conv(n_in, width), conv(width, width))
        self.down = conv(width, 128, 3, stride=2)        # 16 x 16
        self.mid = nn.Sequential(conv(128, 128), conv(128, 128))
        self.up = up(128, width)
        self.out = nn.Sequential(conv(2 * width, width), conv(width, width), nn.Conv2d(width, channels, 1))

    def encode_memory(self, hist: dict | None) -> torch.Tensor | None:
        if not self.history:
            return None
        if self.mode == "scalar":
            return self.memory(hist["action"], hist["r"], hist["valid"], hist["zb"].shape[-1])
        return self.memory(hist["zb"], hist["za"], hist["act"], hist["valid"])

    def forward(self, z: torch.Tensor, act: torch.Tensor, memory: torch.Tensor | None = None) -> torch.Tensor:
        """z (B, C, S, S) normalized latent now; act (B, A, S, S) action planes; memory (B, M, S, S) or None.
        Returns the predicted normalized latent after the wipe."""
        x0 = self.inp(torch.cat([z, act] + ([memory] if self.history else []), dim=1))
        y = self.up(self.mid(self.down(x0)))
        return z + self.out(torch.cat([y, x0], dim=1))


def predicted_mask(wm: SpatialWorldModel, dec, stats: LatentMapStats, z, act, memory=None) -> torch.Tensor:
    """Predicted next frame as a stain mask (B, H, W), values in [0, 1] = expected stain left per pixel."""
    return torch.sigmoid(dec(stats.denorm(wm(z, act, memory))))


@torch.no_grad()
def read_removed_fraction(dec, stats: LatentMapStats, zb: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    """Fraction of the spill removed by a wipe, read from its two (normalized) latents through the frozen
    decoder: vision only. zb, za (N, C, S, S) -> (N,)."""
    before = read_mask(torch.sigmoid(dec(stats.denorm(zb)))).sum(dim=(1, 2))
    after = read_mask(torch.sigmoid(dec(stats.denorm(za)))).sum(dim=(1, 2))
    return (1.0 - after / before.clamp(min=1e-6)).clamp(0, 1)


def patch_onehot(patch_image: np.ndarray, n_patches: int) -> np.ndarray:
    """(K, H, W) float32: 1 where the pixel belongs to the patch."""
    return (patch_image[None] == np.arange(n_patches)[:, None, None]).astype(np.float32)


def planning_depths() -> np.ndarray:
    """Candidate depths of the planner: the positive grid depths that are predicted safe."""
    return DEPTH_GRID[(DEPTH_GRID > 0) & ~predicted_unsafe(DEPTH_GRID)]


def colour_groups(n_lines: int, n_segments: int) -> list[np.ndarray]:
    """Patches grouped so that no two patches of a group are neighbours, not even diagonally."""
    p = np.arange(n_lines * n_segments)
    colour = (p // n_segments % 2) * 2 + p % n_segments % 2
    return [p[colour == c] for c in range(4) if np.any(colour == c)]


@torch.no_grad()
def plan_action(wm: SpatialWorldModel, dec, stats: LatentMapStats, z: torch.Tensor, memory: torch.Tensor | None,
                layout: torch.Tensor, onehot: torch.Tensor, grid: tuple[int, int], initial_total: float,
                chunk: int = 128, predict_mask_fn=None) -> tuple[np.ndarray, dict]:
    """Best action for one state.

    z (1, C, S, S) normalized latent of the current image; memory (1, M, S, S) or None; layout (S, S)
    patch of each latent cell; onehot (K, H, W) patch masks at image resolution; grid = (n_lines,
    n_segments); initial_total = stain amount (decoded-mask units) at the start of the current spill,
    which shares are measured against. Returns the depths per patch (m, 0 = skip) and the predicted
    removed share and objective for every (patch, depth).
    """
    device = z.device
    depths = planning_depths()
    k, g = onehot.shape[0], len(depths)
    groups = colour_groups(*grid)
    now = torch.einsum("hw,khw->k", read_mask(torch.sigmoid(dec(stats.denorm(z))))[0], onehot)      # (K,)
    actions = torch.zeros(len(groups) * g, k, device=device)
    for c, members in enumerate(groups):
        for i, d in enumerate(depths):
            actions[c * g + i, members] = float(d)
    after = []
    for i in range(0, len(actions), chunk):
        a = actions[i:i + chunk]
        mem = None if memory is None else memory.expand(len(a), -1, -1, -1)
        predicted = (predicted_mask(wm, dec, stats, z.expand(len(a), -1, -1, -1), action_planes(a, layout), mem)
                     if predict_mask_fn is None else predict_mask_fn(a, mem))
        masks = read_mask(predicted)
        after.append(torch.einsum("bhw,khw->bk", masks, onehot))
    after = torch.cat(after).view(len(groups), g, k)                                                 # (groups, G, K)
    removed = torch.zeros(k, g, device=device)
    for c, members in enumerate(groups):
        m = torch.as_tensor(members, device=device)
        removed[m] = (now[m][None, :] - after[c][:, m]).T
    share = (removed / max(initial_total, 1e-6)).cpu().numpy()
    gain = share - LAMBDA_FORCE * nominal_force(depths)[None, :] / k
    best = gain.argmax(axis=1)
    action = np.where(gain[np.arange(k), best] > 0, depths[best], 0.0)
    return action, {"removed_share": share, "gain": gain, "depths": depths, "now": now.cpu().numpy()}


def load_patch_encoder(path, device) -> tuple[SpatialEncoder, SpatialDecoder]:
    """The frozen spatial encoder and mask decoder saved by scripts/train_patch_encoder.py."""
    ck = torch.load(path, map_location=device, weights_only=False)
    enc, dec = SpatialEncoder().to(device), SpatialDecoder().to(device)
    enc.load_state_dict(ck["encoder"])
    dec.load_state_dict(ck["decoder"])
    for m in (enc, dec):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return enc, dec


def load_world_model(path, device) -> tuple[SpatialWorldModel, LatentMapStats, dict]:
    """A world model saved by scripts/train_patch_world_model.py, its latent statistics, and the patch layout
    (layout on the latent grid, one-hot patch masks at image resolution, grid = (n_lines, n_segments))."""
    ck = torch.load(path, map_location=device, weights_only=False)
    grid = (int(ck["patch_grid"][0]), int(ck["patch_grid"][1]))
    wm = SpatialWorldModel(history=ck["history"], n_patches=grid[0] * grid[1]).to(device).eval()
    wm.load_state_dict(ck["model"])
    stats = LatentMapStats(ck["latent_mean"].to(device), ck["latent_std"].to(device))
    geometry = {"layout": torch.from_numpy(latent_layout(ck["patch_image"])).to(device),
                "onehot": torch.from_numpy(patch_onehot(ck["patch_image"], grid[0] * grid[1])).to(device),
                "grid": grid}
    return wm, stats, geometry
