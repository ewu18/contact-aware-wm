"""Deciders for closed-loop evaluation: each maps the episode context to the next depth.

A decider is called by env.dataset.run_episode with a context dict:
    image          current overhead image (H, W, 3) uint8
    history        list of earlier wipe records of this episode (image_before, image_after, depth,
                   removed_fraction, ...), across all stains so far
    stain_index, wipe_in_stain
Deciders that are "learned models" only look at images and depths. Reference deciders may use privileged
information, as stated per class: they are bounds, not methods.
"""
import numpy as np
import torch

from env.stain import StainConfig, removal_fraction
from env.task import DEPTH_RANGE, LAMBDA_FORCE, TAU_RANGE, nominal_force, oracle_depth, predicted_unsafe
from learning.models import ImageEncoder, MaskDecoder
from learning.world_model import (DEPTH_GRID, HMAX, LatentStats, LatentWorldModel, plan_depth,
                                  read_removal)

WIDTH = StainConfig().width


def _best_depth(expected_r: np.ndarray) -> float:
    J = expected_r - LAMBDA_FORCE * nominal_force(DEPTH_GRID)
    J[predicted_unsafe(DEPTH_GRID)] = -np.inf
    return float(DEPTH_GRID[int(np.argmax(J))])


class WorldModelDecider:
    """C or D: frozen encoder + latent world model + planner. Sees only images and depths."""

    def __init__(self, wm_path: str, encoder_path: str, device: str = "cpu", planner: str | None = None):
        self.device = torch.device(device)
        ck = torch.load(wm_path, map_location=self.device, weights_only=False)
        self.planner = planner or ck.get("planner", "head")   # "head" (outcome head) or "decode"
        enc_ck = torch.load(encoder_path, map_location=self.device, weights_only=False)
        self.enc, self.dec = ImageEncoder().to(self.device), MaskDecoder().to(self.device)
        self.enc.load_state_dict(enc_ck["encoder"])
        self.dec.load_state_dict(enc_ck["decoder"])
        self.wm = LatentWorldModel(history=ck["history"], head_sees_latent=ck.get("head_sees_latent", False)).to(self.device)
        self.wm.load_state_dict(ck["model"])
        for m in (self.enc, self.dec, self.wm):
            m.eval()
        self.stats = LatentStats(ck["mean"].to(self.device), ck["std"].to(self.device))

    @torch.no_grad()
    def _z(self, images) -> torch.Tensor:
        x = torch.from_numpy(np.stack(images)).to(self.device)
        return self.stats.norm(self.enc(x))

    @torch.no_grad()
    def _history(self, ctx: dict, latent_dim: int) -> dict:
        """History tensors (batch of 1) from the episode's past wipes: images and depths only."""
        past = ctx["history"][-HMAX:]
        d = torch.zeros(1, HMAX, 1, device=self.device)
        zb = torch.zeros(1, HMAX, latent_dim, device=self.device)
        za = torch.zeros_like(zb)
        r = torch.zeros(1, HMAX, 1, device=self.device)
        mask = torch.zeros(1, HMAX, device=self.device)
        if past:
            n = len(past)
            zb[0, :n] = self._z([p["image_before"] for p in past])
            za[0, :n] = self._z([p["image_after"] for p in past])
            d[0, :n, 0] = torch.tensor([p["depth"] for p in past], dtype=torch.float32, device=self.device)
            r[0, :n, 0] = read_removal(self.dec, self.stats, zb[0, :n], za[0, :n])
            mask[0, :n] = 1.0
        return {"d": d, "zb": zb, "za": za, "r": r, "mask": mask}

    @torch.no_grad()
    def __call__(self, ctx: dict) -> float:
        z = self._z([ctx["image"]])
        hist = self._history(ctx, z.shape[1]) if self.wm.history else None
        return plan_depth(self.wm, self.dec, z, self.stats, hist, self.planner)[0]


class PolicyDecider(WorldModelDecider):
    """A or B: Diffusion Policy on the same frozen encoder and history features. Sees only images and depths.

    mode "sample": one sample from the policy (standard Diffusion Policy); "mean": mean of n_samples.
    The depth is clipped to [0.05 cm, deepest predicted-safe depth].
    """

    def __init__(self, policy_path: str, encoder_path: str, mode: str = "sample", n_samples: int = 16,
                 device: str = "cpu"):
        from learning.policy import DiffusionPolicy
        self.device = torch.device(device)
        ck = torch.load(policy_path, map_location=self.device, weights_only=False)
        enc_ck = torch.load(encoder_path, map_location=self.device, weights_only=False)
        self.enc, self.dec = ImageEncoder().to(self.device), MaskDecoder().to(self.device)
        self.enc.load_state_dict(enc_ck["encoder"])
        self.dec.load_state_dict(enc_ck["decoder"])
        self.pol = DiffusionPolicy(history=ck["history"], sees_latent=ck.get("sees_latent", False)).to(self.device)
        self.pol.load_state_dict(ck["model"])
        for m in (self.enc, self.dec, self.pol):
            m.eval()
        self.stats = LatentStats(ck["mean"].to(self.device), ck["std"].to(self.device))
        self.mode, self.n = mode, (1 if mode == "sample" else n_samples)
        safe = DEPTH_GRID[~predicted_unsafe(DEPTH_GRID)]
        self.d_min, self.d_max = float(DEPTH_GRID[0]), float(safe.max())

    @torch.no_grad()
    def __call__(self, ctx: dict) -> float:
        z = self._z([ctx["image"]])
        hist = self._history(ctx, z.shape[1]) if self.pol.history else None
        d = self.pol.sample(z, hist, n=self.n)[0].mean().item()
        return float(np.clip(d, self.d_min, self.d_max))


def max_safe_depth() -> float:
    """Deepest planner-grid depth that is not predicted unsafe under the current F_MAX."""
    return float(DEPTH_GRID[~predicted_unsafe(DEPTH_GRID)].max())


class OracleDecider:
    """E: knows tau (privileged). Uses the measured single-wipe 95 % depth (the demonstrator whose depths
    label the policies), clipped to the safety limit."""

    def __init__(self, tau: float):
        self.tau = tau

    def __call__(self, ctx: dict) -> float:
        return min(oracle_depth(self.tau), max_safe_depth())


class GreedyOracleDecider:
    """F: knows tau (privileged) and the measured response curve, and maximizes the same per-wipe J as the
    planners, under the current LAMBDA_FORCE and F_MAX: a planner with a perfect model and no uncertainty.
    Under the default objective it is within a grid step of E; under a changed objective it adapts."""

    def __init__(self, tau: float):
        self.depth = _best_depth(removal_fraction(nominal_force(DEPTH_GRID), tau, WIDTH))

    def __call__(self, ctx: dict) -> float:
        return self.depth


class BayesDecider:
    """I: the best greedy decision without knowing tau. Uses the measured response curve as the true model,
    a uniform prior over TAU_RANGE, and the outcomes of past wipes as perfectly read observations (the
    simulator's removed fraction; images give the same number within 0.01). Privileged model, not tau."""

    def __init__(self, obs_noise: float = 0.03):
        self.taus = np.linspace(*TAU_RANGE, 241)
        self.obs_noise = obs_noise

    def __call__(self, ctx: dict) -> float:
        logp = np.zeros_like(self.taus)
        for p in ctx["history"]:
            pred = removal_fraction(nominal_force(p["depth"]), self.taus, WIDTH)
            logp += -0.5 * ((p["removed_fraction"] - pred) / self.obs_noise) ** 2
        w = np.exp(logp - logp.max())
        w /= w.sum()
        expected_r = (w[None, :] * removal_fraction(nominal_force(DEPTH_GRID)[:, None], self.taus[None, :], WIDTH)).sum(1)
        return _best_depth(expected_r)


class ProbeDeepenDecider:
    """G: start at 1 cm; keep the depth after a wipe that removed > 90 %, otherwise deepen by 0.5 cm."""

    def __call__(self, ctx: dict) -> float:
        if not ctx["history"]:
            return 0.010
        last = ctx["history"][-1]
        step = 0.0 if last["removed_fraction"] > 0.9 else 0.005
        return float(np.clip(last["depth"] + step, DEPTH_RANGE[0], max_safe_depth()))


class FixedDeepDecider:
    """H: always the deepest depth that is not predicted unsafe."""

    def __call__(self, ctx: dict) -> float:
        return max_safe_depth()
