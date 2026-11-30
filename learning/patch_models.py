"""Neural network modules of the spatial task. Everything is convolutional and pixel-aligned: the
camera is fixed, so a location in a feature map is a location on the table.

SpatialEncoder   128 x 128 RGB image -> latent feature map z (LATENT_CHANNELS x 32 x 32). Shared by
                 all models of the spatial 2 x 2, and frozen after it is trained.
SpatialDecoder   z -> stain mask (128 x 128 logits). Trains the encoder to keep where the stain is
                 and how much is left at each place.

Unlike the vector latent of the one-dimensional task (learning/models.py), the latent keeps its
spatial layout: one latent cell covers 4 x 4 pixels, about 1.25 cm of table.
"""
import torch
import torch.nn as nn

LATENT_CHANNELS = 16
LATENT_SIZE = 32          # latent cells per side
READ_THRESHOLD = 0.05     # decoded mask values below this are treated as "no stain" when amounts are read


def conv(c_in: int, c_out: int, kernel: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2),
                         nn.GroupNorm(8, c_out), nn.SiLU())


def up(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1), nn.GroupNorm(8, c_out), nn.SiLU())


class SpatialEncoder(nn.Module):
    def __init__(self, channels: int = LATENT_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(             # 3 x 128 x 128
            conv(3, 32, 4, stride=2),         # 32 x 64 x 64   (kernel 4, padding 2 -> 65; cropped below)
            conv(32, 64, 4, stride=2),        # 64 x 32 x 32
            conv(64, 64),
            nn.Conv2d(64, channels, 1),
        )

    def forward(self, images_uint8: torch.Tensor) -> torch.Tensor:
        """images: (B, H, W, 3) uint8 -> z: (B, channels, 32, 32)."""
        x = images_uint8.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.net(x)[:, :, :LATENT_SIZE, :LATENT_SIZE]


class SpatialDecoder(nn.Module):
    def __init__(self, channels: int = LATENT_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            conv(channels, 64),
            up(64, 32),                       # 64 x 64
            up(32, 16),                       # 128 x 128
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, channels, 32, 32) -> mask logits (B, 128, 128)."""
        return self.net(z)[:, 0]


def read_mask(mask_probs: torch.Tensor) -> torch.Tensor:
    """Decoded mask with faint values (decoder haze) set to zero, for reading stain amounts."""
    return torch.where(mask_probs > READ_THRESHOLD, mask_probs, torch.zeros_like(mask_probs))
