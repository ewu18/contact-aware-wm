"""Learned deciders for closed-loop evaluation of the spatial task.

PatchWorldModelDecider   C / D / Ds: encodes the current image, builds the memory from the images and
                         actions of the earlier wipes on the table (D: spatial memory; Ds: depths and
                         the removed fraction read from the images only), and plans with the world
                         model (learning/patch_world_model.plan_action). It sees images and its own past
                         actions, nothing else.
"""
import numpy as np
import torch

from learning.patch_models import read_mask
from learning.patch_world_model import (HMAX, action_planes, load_patch_encoder, load_world_model, plan_action,
                                        read_removed_fraction)


class PatchWorldModelDecider:
    def __init__(self, wm_path: str, encoder_path: str, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.enc, self.dec = load_patch_encoder(encoder_path, self.device)
        self.wm, self.stats, self.geo = load_world_model(wm_path, self.device)
        self.initial = 1.0
        self.last_plan = None        # the planner's predictions for the last decision (for inspection)

    def _encode(self, images: list[np.ndarray]) -> torch.Tensor:
        return self.stats.norm(self.enc(torch.from_numpy(np.stack(images)).to(self.device)))

    @torch.no_grad()
    def __call__(self, ctx: dict) -> np.ndarray:
        z = self._encode([ctx["image"]])
        if ctx["wipe_in_stain"] == 0:   # shares are measured against the spill as first seen
            self.initial = float(read_mask(torch.sigmoid(self.dec(self.stats.denorm(z)))).sum())
        memory = None
        if self.wm.history:
            past = ctx["history"][-HMAX:]
            if past:
                zb = self._encode([r["image_before"] for r in past])[None]
                za = self._encode([r["image_after"] for r in past])[None]
                actions = torch.tensor(np.stack([r["action"] for r in past]), dtype=torch.float32, device=self.device)
                act = action_planes(actions, self.geo["layout"])[None]
                valid = torch.ones(1, len(past), device=self.device)
                r = read_removed_fraction(self.dec, self.stats, zb[0], za[0])[None, :, None]
                actions = actions[None]
            else:                        # no wipes yet: one padded slot
                zb = za = torch.zeros((1, 1) + z.shape[1:], device=self.device)
                act = torch.zeros((1, 1) + action_planes(torch.zeros(1, self.geo["onehot"].shape[0], device=self.device),
                                                         self.geo["layout"]).shape[1:], device=self.device)
                valid = torch.zeros(1, 1, device=self.device)
                r = torch.zeros(1, 1, 1, device=self.device)
                actions = torch.zeros(1, 1, self.geo["onehot"].shape[0], device=self.device)
            memory = self.wm.encode_memory({"zb": zb, "za": za, "act": act, "valid": valid, "r": r, "action": actions})
        action, self.last_plan = plan_action(self.wm, self.dec, self.stats, z, memory, self.geo["layout"],
                                             self.geo["onehot"], self.geo["grid"], self.initial)
        return action
