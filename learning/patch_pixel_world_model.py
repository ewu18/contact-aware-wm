"""RGB-to-RGB dynamics baseline with the same spatial action and history as model D.

The frozen spatial encoder is used only to read the predicted stain mask and to encode
past action-outcome images for memory. The state predicted by this model is an RGB image.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from learning.patch_models import conv, up
from learning.patch_world_model import ACTION_CHANNELS, MEMORY_CHANNELS, MemoryEncoder


class PixelWorldModel(nn.Module):
    def __init__(self, history: bool = True):
        super().__init__()
        self.history = history
        self.memory = MemoryEncoder() if history else None
        n_in = 3 + ACTION_CHANNELS + (MEMORY_CHANNELS if history else 0)
        self.inp = nn.Sequential(conv(n_in, 32), conv(32, 32))
        self.down1 = conv(32, 64, stride=2)
        self.down2 = conv(64, 128, stride=2)
        self.mid = nn.Sequential(conv(128, 128), conv(128, 128))
        self.up2 = up(128, 64)
        self.up1 = up(128, 32)
        self.out = nn.Sequential(conv(64, 32), conv(32, 32), nn.Conv2d(32, 3, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def encode_memory(self, hist: dict | None):
        return self.memory(hist["zb"], hist["za"], hist["act"], hist["valid"]) if self.history else None

    def forward(self, image: torch.Tensor, act: torch.Tensor, memory: torch.Tensor | None = None):
        """image (B,3,128,128) in [0,1], act (B,10,128,128) -> next RGB image."""
        if self.history:
            memory = F.interpolate(memory, size=image.shape[-2:], mode="bilinear", align_corners=False)
        x0 = self.inp(torch.cat([image, act] + ([memory] if self.history else []), dim=1))
        x1 = self.down1(x0)
        x2 = self.mid(self.down2(x1))
        y1 = self.up2(x2)
        y0 = self.up1(torch.cat([y1, x1], dim=1))
        return (image + self.out(torch.cat([y0, x0], dim=1))).clamp(0, 1)


def predicted_pixel_logits(wm, enc, dec, image, act, memory=None):
    """Read stain logits from predicted RGB through the frozen encoder and decoder."""
    next_image = wm(image, act, memory)
    z = enc.net(next_image * 2.0 - 1.0)[:, :, :32, :32]
    return dec(z)


def predicted_pixel_mask(wm, enc, dec, image, act, memory=None):
    return torch.sigmoid(predicted_pixel_logits(wm, enc, dec, image, act, memory))
