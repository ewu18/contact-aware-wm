"""Diffusion Policy (A without history, B with history) over the wiping depth.

The 2x2 comparison asks whether a direct policy given the same action-outcome history matches a world
model with a planner (professor's comment 4). The policies here use the same frozen, shared image encoder
and, for B, the same history features as world model D (learning/world_model.HistoryEncoder: depth,
latents before / after, removed fraction read from the images).

Action: the depth d (m), normalized to a in [-1, 1]. Denoising diffusion (DDPM): a small MLP predicts
the noise added to a, given the diffusion step and a conditioning vector; at test time a is sampled by
running the reverse process from Gaussian noise. Labels are oracle-relabeled: every training state gets
the oracle depth of its table, oracle_depth(tau). A policy that cannot see tau therefore learns the
distribution of the oracle depth given what it sees: without history the prior over tables, with
history the posterior. One sample is a "posterior sample" decision; the mean of several samples is the
posterior-mean depth.

What the policy sees. Like the world model's outcome head, the policies condition on the history only
(plus a constant), not on the current latent: every training stain belongs to a single table, so a
network that sees the current image can memorize the training tables' tau from their stain shapes, and
the oracle label does not depend on anything else in the current image. sees_latent=True restores the
latent input for an ablation.
"""
import math

import torch
import torch.nn as nn

from learning.models import LATENT_DIM
from learning.world_model import HistoryEncoder, mlp

D_MID, D_HALF = 0.015, 0.015          # depth (m) = D_MID + D_HALF * a
T_STEPS = 50


def to_action(d):
    return (d - D_MID) / D_HALF


def to_depth(a):
    return D_MID + D_HALF * a


def cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, T, T + 1) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f[1:] / f[0]).clamp(1e-5, 1.0)


def step_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    x = t.float()[:, None] * freqs[None, :]
    return torch.cat([x.sin(), x.cos()], dim=1)


class DiffusionPolicy(nn.Module):
    def __init__(self, history: bool, sees_latent: bool = False, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.history, self.sees_latent = history, sees_latent
        self.henc = HistoryEncoder(latent_dim) if history else None
        n_cond = 1 + (latent_dim if sees_latent else 0) + (self.henc.out_dim if history else 0)
        self.cond = mlp(n_cond, 128, width=256, layers=2)
        self.eps = mlp(1 + 32 + 128, 1, width=256, layers=4)
        ab = cosine_alpha_bar(T_STEPS)
        self.register_buffer("alpha_bar", ab)
        alphas = torch.cat([ab[:1], ab[1:] / ab[:-1]])
        self.register_buffer("alphas", alphas)

    def condition(self, z, hist=None):
        parts = [torch.ones_like(z[:, :1])]
        if self.sees_latent:
            parts.append(z)
        if self.history:
            parts.append(self.henc(hist["d"], hist["zb"], hist["za"], hist["r"], hist["mask"]))
        return self.cond(torch.cat(parts, dim=1))

    def predict_noise(self, a_t, t, c):
        return self.eps(torch.cat([a_t, step_embedding(t), c], dim=1))

    def loss(self, d, z, hist=None):
        """d (B, 1) label depth in m; z (B, latent) normalized latents; hist as for the world model."""
        a0 = to_action(d)
        t = torch.randint(0, T_STEPS, (len(a0),), device=a0.device)
        noise = torch.randn_like(a0)
        ab = self.alpha_bar[t][:, None]
        a_t = ab.sqrt() * a0 + (1 - ab).sqrt() * noise
        return ((self.predict_noise(a_t, t, self.condition(z, hist)) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, z, hist=None, n: int = 16, generator=None) -> torch.Tensor:
        """n depth samples (m) per state: (B, n)."""
        B = len(z)
        c = self.condition(z, hist).repeat_interleave(n, dim=0)
        a = torch.randn((B * n, 1), device=z.device, generator=generator)
        for k in reversed(range(T_STEPS)):
            t = torch.full((B * n,), k, device=z.device, dtype=torch.long)
            eps = self.predict_noise(a, t, c)
            alpha, ab = self.alphas[k], self.alpha_bar[k]
            mean = (a - (1 - alpha) / (1 - ab).sqrt() * eps) / alpha.sqrt()
            if k > 0:
                var = (1 - alpha) * (1 - self.alpha_bar[k - 1]) / (1 - ab)
                a = mean + var.sqrt() * torch.randn(a.shape, device=z.device, generator=generator)
            else:
                a = mean
        return to_depth(a.clamp(-1.2, 1.2)).view(B, n)
