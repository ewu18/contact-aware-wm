"""Camera noise model for the overhead camera.

The renderer is noise-free, so the difference between two images can be read to a fraction of a gray
level: a wipe that removes 0.03 % of a stain changes about three pixels by one level. A real camera
cannot see that. Noise is added when an image is observed (training and evaluation), not when the
dataset is rendered, so the data on disk stay noise-free and the noise is redrawn every time.

Model, per image:
    x = round(clip(gain * image + N(0, PIXEL_STD^2), 0, 255)),   gain ~ N(1, GAIN_STD^2)
PIXEL_STD is sensor noise per pixel and channel (gray levels); GAIN_STD is frame-to-frame exposure
jitter. Both are modest values for an indoor RGB camera.
"""
import numpy as np

PIXEL_STD = 3.0
GAIN_STD = 0.01


def add_camera_noise(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """images: (..., H, W, 3) uint8 -> noisy uint8 of the same shape (numpy, for the environment)."""
    x = images.astype(np.float32)
    lead = x.shape[:-3]
    gain = 1.0 + GAIN_STD * rng.standard_normal(lead + (1, 1, 1)).astype(np.float32)
    x = x * gain + PIXEL_STD * rng.standard_normal(x.shape).astype(np.float32)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def add_camera_noise_torch(images, generator=None):
    """images: (B, H, W, 3) uint8 tensor -> noisy uint8 tensor on the same device (for training)."""
    import torch
    x = images.float()
    gain = 1.0 + GAIN_STD * torch.randn((x.shape[0], 1, 1, 1), device=x.device, generator=generator)
    x = x * gain + PIXEL_STD * torch.randn(x.shape, device=x.device, generator=generator)
    return x.round().clamp(0, 255).to(torch.uint8)


class NoisyCameraEnv:
    """Wraps a WipeEnv so every image it returns is observed through the noisy camera.

    Each image is noised once, when it is captured, so the image a decider sees now is the same one it
    later finds in its history (as in a real episode).
    """

    def __init__(self, env, rng: np.random.Generator):
        self.env, self.rng = env, rng

    def reset(self, *args, **kwargs):
        return add_camera_noise(self.env.reset(*args, **kwargs), self.rng)

    def new_stain(self, *args, **kwargs):
        return add_camera_noise(self.env.new_stain(*args, **kwargs), self.rng)

    def step(self, depth):
        image, info = self.env.step(depth)
        return add_camera_noise(image, self.rng), info

    def __getattr__(self, name):
        return getattr(self.env, name)
