"""Turn spatial-task episode files (env/patch_dataset.py) into training arrays.

Frame cache (one .npz per dataset directory, rebuilt when the set of episode files changes). A frame
is one observed image; the image after a wipe is the image before the next wipe on the same spill, so
it is stored once.

    images         (N, H, W, 3) uint8    overhead images (noise-free; camera noise is added when read)
    masks          (N, H, W) uint8       ground-truth stain amount per pixel (0-255), privileged
    episode        (N,) int32            episode of each frame
    pair_before    (P,) int64            frame index of the image before each wipe
    pair_after     (P,) int64            frame index of the image after each wipe
    pair_action    (P, K) float32        commanded depth per patch (m), 0 = skipped
    pair_oracle_J, pair_oracle_d95 (P, K) float32   oracle actions for the state before the wipe
    pair_removed   (P,) float32          true fraction of the spill removed by the wipe
    pair_episode   (P,) int32;  pair_stain (P,) int16
    episode_tau    (E, H, W) float16     hidden tau map in image coordinates (privileged, analysis only)
    episode_schedule (E,) str            data-collection schedule
    patch_image    (H, W) int8           patch seen at each pixel (-1 outside the workspace)
    patch_grid     (2,) int16            (n_lines, n_segments)

Pairs are stored in wipe order within each episode, so the history of pair p is every earlier pair
with the same pair_episode. Masks, tau maps and the patch layout are resampled into image coordinates
with the homography that paints the stain (env/render.py), so they are pixel-aligned with the images.
"""
import zlib
from pathlib import Path

import numpy as np

from env.patch_dataset import load_patch_episode
from learning.data import _painter


def patch_layout_image(painter, patch_index: np.ndarray) -> np.ndarray:
    """Patch seen at every pixel center (nearest grid cell); -1 where the pixel is outside the grid."""
    n = patch_index.shape[0]
    i = np.floor(painter.i0 + painter.fi + 0.5).astype(int)
    j = np.floor(painter.j0 + painter.fj + 0.5).astype(int)
    inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    out = np.full(i.shape, -1, dtype=np.int8)
    out[inside] = patch_index[i[inside], j[inside]]
    return out


def grid_to_image(painter, values: np.ndarray) -> np.ndarray:
    """Nearest-cell resampling of a grid quantity (e.g. the tau map) into image coordinates; 0 outside."""
    n = values.shape[0]
    i = np.clip(np.floor(painter.i0 + painter.fi + 0.5).astype(int), 0, n - 1)
    j = np.clip(np.floor(painter.j0 + painter.fj + 0.5).astype(int), 0, n - 1)
    out = values[i, j].astype(np.float32)
    outside = (painter.i0 < -1) | (painter.i0 > n - 1) | (painter.j0 < -1) | (painter.j0 > n - 1)
    out[outside] = 0.0
    return out


def patch_frame_cache(data_dir: str | Path, menagerie_dir: str = "mujoco_menagerie", verbose: bool = True) -> dict:
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"no episode files in {data_dir}")
    key = zlib.crc32(("patch v1|" + "|".join(f.name for f in files)).encode())
    cache_path = data_dir / "frames_cache.npz"
    if cache_path.exists():
        with np.load(cache_path) as f:
            if int(f["key"]) == key:
                return {k: f[k] for k in f.files}

    painter, layout, grid = None, None, None
    images, masks, episode = [], [], []
    pb, pa, pact, pj, p95, pr, pe, ps = [], [], [], [], [], [], [], []
    taus, schedules = [], []
    for e, path in enumerate(files):
        ep = load_patch_episode(path)
        if painter is None:
            painter = _painter(128 if not len(ep["image_before"]) else ep["image_before"].shape[1], menagerie_dir)
            if "patch_index" in ep:
                patch_index = ep["patch_index"]
            else:                                    # episode written before the layout was stored
                from env.patch_env import PatchWipeEnv
                env = PatchWipeEnv(menagerie_dir=menagerie_dir)
                patch_index = env.patch_index
                env.close()
            layout = patch_layout_image(painter, patch_index)
            grid = np.array([ep["n_lines"], ep["n_segments"]], dtype=np.int16)
        taus.append(grid_to_image(painter, ep["tau_map"]).astype(np.float16))
        schedules.append(ep["schedule"])

        def add_frame(image, amount):
            images.append(image)
            masks.append(np.round(255 * painter.sample(amount.astype(np.float64))).astype(np.uint8))
            episode.append(e)
            return len(images) - 1

        previous = None           # (stain index, frame index of the previous wipe's image_after)
        for w in range(len(ep["action"])):
            stain = int(ep["stain_index"][w])
            if previous is not None and previous[0] == stain:
                before = previous[1]                 # same image as the previous wipe's image_after
            else:
                before = add_frame(ep["image_before"][w], ep["amount_before"][w])
            after = add_frame(ep["image_after"][w], ep["amount_after"][w])
            previous = (stain, after)
            pb.append(before)
            pa.append(after)
            pact.append(ep["action"][w])
            pj.append(ep["oracle_J"][w])
            p95.append(ep["oracle_d95"][w])
            pr.append(ep["removed_fraction"][w])
            pe.append(e)
            ps.append(stain)
        if verbose and (e + 1) % 1000 == 0:
            print(f"  frame cache: {e + 1}/{len(files)} episodes")
    cache = {
        "images": np.stack(images), "masks": np.stack(masks), "episode": np.array(episode, dtype=np.int32),
        "pair_before": np.array(pb, dtype=np.int64), "pair_after": np.array(pa, dtype=np.int64),
        "pair_action": np.array(pact, dtype=np.float32), "pair_oracle_J": np.array(pj, dtype=np.float32),
        "pair_oracle_d95": np.array(p95, dtype=np.float32), "pair_removed": np.array(pr, dtype=np.float32),
        "pair_episode": np.array(pe, dtype=np.int32), "pair_stain": np.array(ps, dtype=np.int16),
        "episode_tau": np.stack(taus), "episode_schedule": np.array(schedules),
        "patch_image": layout, "patch_grid": grid, "key": np.int64(key),
    }
    np.savez_compressed(cache_path, **cache)
    return cache


def patch_sums(maps: np.ndarray, patch_image: np.ndarray, n_patches: int) -> np.ndarray:
    """Sum of each map (B, H, W) over the pixels of each patch -> (B, n_patches)."""
    flat = maps.reshape(len(maps), -1)
    index = patch_image.ravel()
    out = np.zeros((len(maps), n_patches), dtype=np.float64)
    for p in range(n_patches):
        out[:, p] = flat[:, index == p].sum(axis=1)
    return out
