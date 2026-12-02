"""Learned deciders for closed-loop evaluation of the spatial task. They see the images (through the
noisy camera) and their own past actions, nothing else.

PatchWorldModelDecider   C / D / Ds: encodes the current image, builds the memory from the images and
                         actions of the earlier wipes on the table (D: spatial memory; Ds: depths and
                         the removed fraction read from the images only), and plans with the world
                         model (learning/patch_world_model.plan_action).
PatchPolicyDecider       A / B: samples the action from the Diffusion Policy (learning/patch_policy.py);
                         mode "sample" uses one sample, "median" the per-patch median of several.
"""
import numpy as np
import torch

from env.patch_task import safe_depths
from learning.patch_models import read_mask
from learning.patch_world_model import (HMAX, ACTION_CHANNELS, LatentMapStats, action_planes, latent_layout,
                                        load_patch_encoder, load_world_model, plan_action, read_removed_fraction)
from learning.patch_pixel_world_model import PixelWorldModel, predicted_pixel_mask


class _LearnedDecider:
    """Shared by the learned deciders: encoding images and assembling the history tensors."""

    def _setup(self, encoder_path: str, device) -> None:
        self.device = torch.device(device)
        self.enc, self.dec = load_patch_encoder(encoder_path, self.device)

    def _encode(self, images: list[np.ndarray]) -> torch.Tensor:
        return self.stats.norm(self.enc(torch.from_numpy(np.stack(images)).to(self.device)))

    def _history(self, ctx: dict, z: torch.Tensor, layout: torch.Tensor, n_patches: int) -> dict:
        past = ctx["history"][-HMAX:]
        if past:
            zb = self._encode([r["image_before"] for r in past])
            za = self._encode([r["image_after"] for r in past])
            actions = torch.tensor(np.stack([r["action"] for r in past]), dtype=torch.float32, device=self.device)
            return {"zb": zb[None], "za": za[None], "act": action_planes(actions, layout)[None],
                    "valid": torch.ones(1, len(past), device=self.device), "action": actions[None],
                    "r": read_removed_fraction(self.dec, self.stats, zb, za)[None, :, None]}
        s = z.shape[-1]                  # no wipes yet: one padded slot
        return {"zb": torch.zeros((1, 1) + z.shape[1:], device=self.device),
                "za": torch.zeros((1, 1) + z.shape[1:], device=self.device),
                "act": torch.zeros(1, 1, ACTION_CHANNELS, s, s, device=self.device),
                "valid": torch.zeros(1, 1, device=self.device),
                "action": torch.zeros(1, 1, n_patches, device=self.device),
                "r": torch.zeros(1, 1, 1, device=self.device)}


class PatchWorldModelDecider(_LearnedDecider):
    def __init__(self, wm_path: str, encoder_path: str, device: str | torch.device = "cpu"):
        self._setup(encoder_path, device)
        self.wm, self.stats, self.geo = load_world_model(wm_path, self.device)
        self.initial = 1.0
        self.last_plan = None        # the planner's predictions for the last decision (for inspection)

    @torch.no_grad()
    def __call__(self, ctx: dict) -> np.ndarray:
        z = self._encode([ctx["image"]])
        if ctx["wipe_in_stain"] == 0:   # shares are measured against the spill as first seen
            self.initial = float(read_mask(torch.sigmoid(self.dec(self.stats.denorm(z)))).sum())
        memory = None
        if self.wm.history:
            memory = self.wm.encode_memory(self._history(ctx, z, self.geo["layout"], self.geo["onehot"].shape[0]))
        action, self.last_plan = plan_action(self.wm, self.dec, self.stats, z, memory, self.geo["layout"],
                                             self.geo["onehot"], self.geo["grid"], self.initial)
        return action


class PatchPixelWorldModelDecider(_LearnedDecider):
    """RGB dynamics baseline; same image history, mask reader, and planner as D."""

    def __init__(self, wm_path: str, encoder_path: str, device: str | torch.device = "cpu"):
        self._setup(encoder_path, device)
        ck = torch.load(wm_path, map_location=self.device, weights_only=False)
        self.wm = PixelWorldModel(history=True).to(self.device).eval()
        self.wm.load_state_dict(ck["model"])
        self.stats = LatentMapStats(ck["latent_mean"].to(self.device), ck["latent_std"].to(self.device))
        grid = (int(ck["patch_grid"][0]), int(ck["patch_grid"][1]))
        patch_image = ck["patch_image"]
        from learning.patch_world_model import patch_onehot
        self.geo = {"layout": torch.from_numpy(latent_layout(patch_image)).to(self.device),
                    "pixel_layout": torch.from_numpy(patch_image.astype(np.int64)).to(self.device),
                    "onehot": torch.from_numpy(patch_onehot(patch_image, grid[0] * grid[1])).to(self.device),
                    "grid": grid}
        self.initial = 1.0
        self.last_plan = None

    @torch.no_grad()
    def __call__(self, ctx: dict) -> np.ndarray:
        raw = torch.from_numpy(np.asarray(ctx["image"]).copy()).to(self.device)
        image = raw.permute(2, 0, 1)[None].float() / 255.0
        z = self.stats.norm(self.enc(raw[None]))
        if ctx["wipe_in_stain"] == 0:
            self.initial = float(read_mask(torch.sigmoid(self.dec(self.stats.denorm(z)))).sum())
        hist = self._history(ctx, z, self.geo["layout"], self.geo["onehot"].shape[0])
        memory = self.wm.encode_memory(hist)

        def predict(actions, mem):
            planes = action_planes(actions, self.geo["pixel_layout"])
            return predicted_pixel_mask(self.wm, self.enc, self.dec,
                                        image.expand(len(actions), -1, -1, -1), planes, mem)

        action, self.last_plan = plan_action(self.wm, self.dec, self.stats, z, memory,
                                             self.geo["layout"], self.geo["onehot"],
                                             self.geo["grid"], self.initial, predict_mask_fn=predict)
        return action


class PatchPolicyDecider(_LearnedDecider):
    def __init__(self, policy_path: str, encoder_path: str, mode: str = "sample", n_samples: int = 8,
                 device: str | torch.device = "cpu"):
        from learning.patch_policy import PatchDiffusionPolicy
        self._setup(encoder_path, device)
        ck = torch.load(policy_path, map_location=self.device, weights_only=False)
        self.n_patches = int(ck["patch_grid"][0]) * int(ck["patch_grid"][1])
        self.policy = PatchDiffusionPolicy(history=bool(ck["history"]), n_patches=self.n_patches).to(self.device).eval()
        self.policy.load_state_dict(ck["model"])
        self.stats = LatentMapStats(ck["latent_mean"].to(self.device), ck["latent_std"].to(self.device))
        self.layout = torch.from_numpy(latent_layout(ck["patch_image"])).to(self.device)
        self.mode, self.n = mode, (1 if mode == "sample" else n_samples)

    @torch.no_grad()
    def __call__(self, ctx: dict) -> np.ndarray:
        from learning.patch_policy import decide
        z = self._encode([ctx["image"]])
        hist = self._history(ctx, z, self.layout, self.n_patches) if self.policy.history else None
        action = decide(self.policy.sample(z, self.layout, hist, n=self.n), self.mode)[0].cpu().numpy()
        return np.where(action > 0, np.clip(action, 0.0005, safe_depths()[-1]), 0.0)
