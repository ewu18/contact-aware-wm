"""Neural network modules shared by the world models and the policies.

ImageEncoder   128 x 128 RGB image -> latent z (LATENT_DIM). Shared by all four models of the 2 x 2.
MaskDecoder    z -> stain mask (128 x 128, values in [0, 1]). Trains the encoder to keep exactly the
               information that matters for the task: where the stain is and how much is left.
"""
import torch
import torch.nn as nn

LATENT_DIM = 64


def _conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, stride=2, padding=1), nn.GroupNorm(8, c_out), nn.SiLU())


def _up_block(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1), nn.GroupNorm(8, c_out), nn.SiLU())


class ImageEncoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(                       # 3 x 128 x 128
            _conv_block(3, 32),                         # 32 x 64 x 64
            _conv_block(32, 64),                        # 64 x 32 x 32
            _conv_block(64, 128),                       # 128 x 16 x 16
            _conv_block(128, 256),                      # 256 x 8 x 8
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, latent_dim),
        )

    def forward(self, images_uint8: torch.Tensor) -> torch.Tensor:
        """images: (B, H, W, 3) uint8 -> z: (B, latent_dim)."""
        x = images_uint8.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.net(x)


class MaskDecoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)
        self.net = nn.Sequential(
            _up_block(256, 128),                        # 16 x 16
            _up_block(128, 64),                         # 32 x 32
            _up_block(64, 32),                          # 64 x 64
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),   # 128 x 128 logits
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim) -> mask logits (B, 128, 128)."""
        return self.net(self.fc(z).view(-1, 256, 8, 8))[:, 0]
