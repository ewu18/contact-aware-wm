"""Step 6 check: stain overlay on the overhead camera image.

Part 1 (projection accuracy): place small red test squares at known table positions, render the real
  camera image, find each square's pixel centroid, and compare it with the homography prediction.
Part 2 (arm out of view): count robot pixels in the overhead image (segmentation rendering) with the
  arm parked (must be 0) and at home (must be > 0, as a sanity check of the counter).
Part 3 (stain round trip): paint a random stain onto the parked image, recover the stain amount from
  the pixel colors, map it back onto the grid, and compare with the true stain.

Usage:
    python scripts/check_render.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.render import STAIN_ALPHA, STAIN_RGB, OverheadCamera, StainPainter, robot_pixels  # noqa: E402
from env.scene import SceneConfig, build_spec  # noqa: E402
from env.stain import StainConfig, StainField, random_stain  # noqa: E402

SIZES = [480, 128]   # image sizes to test (square); 128 x 128 is the planned training resolution
OUT = Path("outputs/step6")


def settle(model, data, key: str) -> None:
    """Put the arm in a keyframe pose (kinematics only; the image is taken while the arm is still)."""
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key))
    mujoco.mj_forward(model, data)


def part1_projection(cfg: SceneConfig) -> None:
    spec = build_spec("mujoco_menagerie", cfg)
    wx, wy = cfg.workspace_center_xy
    h = cfg.workspace_half_size
    offsets = [-0.8 * h, 0.0, 0.8 * h]
    markers = [np.array([wx + dx, wy + dy]) for dx in offsets for dy in offsets]
    for k, m in enumerate(markers):
        spec.worldbody.add_geom(name=f"marker{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[m[0], m[1], cfg.table_height + 0.0005], size=[0.006, 0.006, 0.0005],
                                rgba=[1, 0, 0, 1], contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    settle(model, data, "park")
    print("Part 1: homography vs. rendered marker centroids (9 red squares on the table)")
    for size in SIZES:
        cam = OverheadCamera(model, data, cfg.table_height, size, size)
        with mujoco.Renderer(model, height=size, width=size) as renderer:
            renderer.update_scene(data, camera="overhead")
            rgb = renderer.render().astype(int)
        red = (rgb[..., 0] > 150) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)
        rows, cols = np.nonzero(red)
        pix = np.stack([cols + 0.5, rows + 0.5], axis=-1)
        errors = []
        for m in markers:
            pred = cam.world_to_pixel(m)
            near = np.linalg.norm(pix - pred, axis=1) < 0.03 * size  # pixels of this marker only
            centroid = pix[near].mean(axis=0)
            errors.append(np.linalg.norm(centroid - pred))
        print(f"  {size} x {size}: max error = {max(errors):.2f} px, mean = {np.mean(errors):.2f} px "
              f"(1 px = {1000 * cam.pixel_size_on_table():.1f} mm on the table)")


def part2_arm(cfg: SceneConfig) -> None:
    model = build_spec("mujoco_menagerie", cfg).compile()
    data = mujoco.MjData(model)
    print("Part 2: robot pixels in the overhead image")
    with mujoco.Renderer(model, height=128, width=128) as renderer:
        for key in ["park", "panda/home"]:
            settle(model, data, key)
            print(f"  {key:<11}: {robot_pixels(model, data, renderer)} robot pixels")


def part3_roundtrip(cfg: SceneConfig):
    model = build_spec("mujoco_menagerie", cfg).compile()
    data = mujoco.MjData(model)
    settle(model, data, "park")
    stain_cfg = StainConfig()
    field = StainField(cfg.workspace_center_xy, cfg.workspace_half_size, cfg.pad_radius, stain_cfg)
    margin = int(np.ceil(cfg.pad_radius / stain_cfg.resolution))
    field.set_amount(random_stain(field.n, np.random.default_rng(3), margin_cells=margin))
    X, Y = field.cell_centers()
    print("Part 3: paint a stain, recover it from the image, compare on the grid")
    images = {}
    for size in SIZES:
        cam = OverheadCamera(model, data, cfg.table_height, size, size)
        painter = StainPainter(cam, field)
        with mujoco.Renderer(model, height=size, width=size) as renderer:
            renderer.update_scene(data, camera="overhead")
            clean = renderer.render()
        stained = painter.paint(clean, field.amount)
        # Recover per-pixel amount from color: pixel = table - a * (table - stain), a = alpha * s.
        table_rgb = np.median(clean.reshape(-1, 3), axis=0).astype(float)
        diff = table_rgb - STAIN_RGB
        s_img = ((table_rgb - stained.astype(float)) @ diff) / (STAIN_ALPHA * diff @ diff)
        # Read the recovered image back at every grid cell center (nearest pixel).
        uv = cam.world_to_pixel(np.stack([X, Y], axis=-1))
        col = np.clip(np.floor(uv[..., 0]).astype(int), 0, size - 1)
        row = np.clip(np.floor(uv[..., 1]).astype(int), 0, size - 1)
        s_back = np.clip(s_img[row, col], 0, 1)
        err = np.abs(s_back - field.amount)
        interior = field.amount > 0.99
        print(f"  {size} x {size}: table pixel std (clean image) = {clean.reshape(-1, 3).std(axis=0).max():.2f}; "
              f"mean |error| = {err.mean():.3f}, inside the stain = {err[interior].mean():.3f}, "
              f"stained area true / recovered = {(field.amount > 0.5).sum()} / {(s_back > 0.5).sum()} cells")
        images[size] = (clean, stained)
    return images, field


def save_images(images) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for size, (clean, stained) in images.items():
        Image.fromarray(clean).save(OUT / f"clean_{size}.png")
        Image.fromarray(stained).save(OUT / f"stained_{size}.png")
    # Side-by-side preview, the 128 px image upscaled so it can be compared by eye.
    big = Image.fromarray(images[480][1])
    small = Image.fromarray(images[128][1]).resize((480, 480), Image.NEAREST)
    combo = Image.new("RGB", (960, 480))
    combo.paste(big, (0, 0))
    combo.paste(small, (480, 0))
    combo.save(OUT / "stained_480_vs_128.png")
    print(f"Saved images to {OUT.resolve()}")


def main() -> None:
    cfg = SceneConfig()
    part1_projection(cfg)
    print()
    part2_arm(cfg)
    print()
    images, _ = part3_roundtrip(cfg)
    save_images(images)


if __name__ == "__main__":
    main()
