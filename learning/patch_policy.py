"""Diffusion Policy for the spatial task: A (no history) and B (with the spatial memory).

The policy outputs the action directly, 18 depths (one per patch, 0 = skip), without predicting the
next frame. It works on the same frozen spatial encoder as the world models; B builds its memory map
with the same architecture as world model D (learning/patch_world_model.MemoryEncoder), trained with
the policy. This is the direct-policy row of the 2 x 2.

Conditioning. A small convolutional network turns the current latent map (and the memory map) into a
feature map; averaging it over each patch gives one feature vector per patch. Unlike the policies of
the one-dimensional task, these must see the current image: where the stain is decides which patches
to wipe at all.

Denoiser. The action is treated as 18 tokens, one per patch: (noisy depth, the patch's feature vector,
the diffusion step) plus a learned position embedding. A small transformer lets the patches attend to
each other, so a sampled action is coherent across a region, and predicts the noise of every depth
(DDPM, 50 steps, cosine schedule, as in learning/policy.py).

Labels. Every training state is labelled with the action of the oracle that knows the tau map
(oracle_J in the dataset). A policy that cannot see tau learns the distribution of that action given
what it sees: the prior without history, the posterior with it.

Actions. Depths are normalized to [-1, 1] over 0-3 cm; a skipped patch is depth 0. The oracle never
wipes shallower than about 0.9 cm, so sampled depths below SKIP_BELOW count as "skip".
"""
import torch
import torch.nn as nn

from env.task import DEPTH_RANGE
from learning.patch_models import LATENT_CHANNELS, conv, up
from learning.patch_world_model import MEMORY_CHANNELS, MemoryEncoder
from learning.policy import T_STEPS, cosine_alpha_bar, step_embedding

D_HALF = DEPTH_RANGE[1] / 2          # depth (m) = D_HALF * (a + 1)
SKIP_BELOW = 0.004                   # m


def to_action(depth: torch.Tensor) -> torch.Tensor:
    return depth / D_HALF - 1.0


def to_depth(a: torch.Tensor) -> torch.Tensor:
    return D_HALF * (a + 1.0)


class PatchDiffusionPolicy(nn.Module):
    def __init__(self, history: bool, n_patches: int = 18, channels: int = LATENT_CHANNELS, width: int = 128):
        super().__init__()
        self.history, self.n_patches = history, n_patches
        self.memory = MemoryEncoder(channels) if history else None
        n_in = channels + (MEMORY_CHANNELS if history else 0)
        self.inp = nn.Sequential(conv(n_in, 64), conv(64, 64))
        self.down = conv(64, 128, 3, stride=2)
        self.mid = nn.Sequential(conv(128, 128), conv(128, 128))
        self.up = up(128, 64)
        self.out = conv(128, 64)
        self.token = nn.Linear(1 + 64 + 32, width)
        self.position = nn.Parameter(torch.zeros(n_patches, width))
        layer = nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=2 * width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.denoiser = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.eps = nn.Linear(width, 1)
        ab = cosine_alpha_bar(T_STEPS)
        self.register_buffer("alpha_bar", ab)
        self.register_buffer("alphas", torch.cat([ab[:1], ab[1:] / ab[:-1]]))

    def condition(self, z: torch.Tensor, layout: torch.Tensor, hist: dict | None = None) -> torch.Tensor:
        """z (B, C, S, S) normalized latent; layout (S, S) patch of each cell (-1 outside); hist as for the
        world model. Returns one feature vector per patch, (B, K, 64)."""
        parts = [z]
        if self.history:
            parts.append(self.memory(hist["zb"], hist["za"], hist["act"], hist["valid"]))
        x0 = self.inp(torch.cat(parts, dim=1))
        f = self.out(torch.cat([self.up(self.mid(self.down(x0))), x0], dim=1))            # (B, 64, S, S)
        member = (layout[None] == torch.arange(self.n_patches, device=z.device)[:, None, None]).to(f.dtype)
        return torch.einsum("bchw,khw->bkc", f, member / member.sum(dim=(1, 2), keepdim=True).clamp(min=1))

    def predict_noise(self, a_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """a_t (B, K) noisy actions; t (B,) steps; cond (B, K, 64). Returns the predicted noise (B, K)."""
        step = step_embedding(t)[:, None, :].expand(-1, self.n_patches, -1)
        x = self.token(torch.cat([a_t[..., None], cond, step], dim=-1)) + self.position
        return self.eps(self.denoiser(x))[..., 0]

    def loss(self, depths: torch.Tensor, z: torch.Tensor, layout: torch.Tensor, hist: dict | None = None) -> torch.Tensor:
        """depths (B, K) label action in m (0 = skip)."""
        a0 = to_action(depths)
        t = torch.randint(0, T_STEPS, (len(a0),), device=a0.device)
        noise = torch.randn_like(a0)
        ab = self.alpha_bar[t][:, None]
        a_t = ab.sqrt() * a0 + (1 - ab).sqrt() * noise
        return ((self.predict_noise(a_t, t, self.condition(z, layout, hist)) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, z: torch.Tensor, layout: torch.Tensor, hist: dict | None = None, n: int = 1,
               generator=None) -> torch.Tensor:
        """n sampled actions per state, depths in m with skipped patches at 0: (B, n, K)."""
        b = len(z)
        cond = self.condition(z, layout, hist).repeat_interleave(n, dim=0)
        a = torch.randn((b * n, self.n_patches), device=z.device, generator=generator)
        for k in reversed(range(T_STEPS)):
            t = torch.full((b * n,), k, device=z.device, dtype=torch.long)
            eps = self.predict_noise(a, t, cond)
            alpha, ab = self.alphas[k], self.alpha_bar[k]
            mean = (a - (1 - alpha) / (1 - ab).sqrt() * eps) / alpha.sqrt()
            if k > 0:
                var = (1 - alpha) * (1 - self.alpha_bar[k - 1]) / (1 - ab)
                a = mean + var.sqrt() * torch.randn(a.shape, device=z.device, generator=generator)
            else:
                a = mean
        depth = to_depth(a.clamp(-1.0, 1.0))
        return torch.where(depth < SKIP_BELOW, torch.zeros_like(depth), depth).view(b, n, self.n_patches)


def decide(samples: torch.Tensor, mode: str = "sample") -> torch.Tensor:
    """One action per state from its samples (B, n, K): "sample" takes the first sample; "median" wipes a
    patch if most samples do, at the median depth of the samples that wipe it."""
    if mode == "sample":
        return samples[:, 0]
    wiped = samples > 0
    depth = torch.where(wiped, samples, torch.full_like(samples, float("nan"))).nanmedian(dim=1).values
    return torch.where(wiped.float().mean(dim=1) > 0.5, depth.nan_to_num(0.0), torch.zeros_like(depth))
