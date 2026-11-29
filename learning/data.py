"""Turn episode files into training arrays.

Frame cache (one .npz per dataset directory, rebuilt when the set of episode files changes):
    images        (N, H, W, 3) uint8    every image_before and image_after of every wipe
    masks         (N, H, W) uint8       ground-truth stain amount per pixel (0-255), privileged
    episode       (N,) int32            episode number of each frame
    pair_before   (P,) int64            frame index of the image before each wipe
    pair_after    (P,) int64            frame index of the image after each wipe
    pair_depth    (P,) float32          commanded depth of the wipe (m)
    pair_removed  (P,) float32          true fraction of the stain removed by the wipe
    pair_episode  (P,) int32
    pair_tau      (P,) float32            hidden threshold of the episode, privileged (analysis only)
    pair_stain    (P,) int16              which stain of the episode the wipe was on
Pairs are stored in wipe order within each episode, so the history of pair p is every earlier pair
with the same pair_episode.

The mask is the stain grid resampled into image coordinates with the same homography that paints the
stain (env/render.py), so it is pixel-aligned with the image. It is supervision only: models never see
it as input.
"""
import zlib
from pathlib import Path

import mujoco
import numpy as np

from env.dataset import load_episode
from env.render import OverheadCamera, StainPainter
from env.scene import SceneConfig, build_spec
from env.stain import StainConfig, StainField


def _painter(image_size: int, menagerie_dir: str = "mujoco_menagerie") -> StainPainter:
    scene = SceneConfig()
    model = build_spec(menagerie_dir, scene).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = OverheadCamera(model, data, scene.table_height, image_size, image_size)
    field = StainField(scene.workspace_center_xy, scene.workspace_half_size, scene.pad_radius, StainConfig())
    return StainPainter(camera, field)


def frame_cache(data_dir: str | Path, menagerie_dir: str = "mujoco_menagerie") -> dict:
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"no episode files in {data_dir}")
    key = zlib.crc32(("v2|" + "|".join(f.name for f in files)).encode())  # bump "v2" when the format changes
    cache_path = data_dir / "frames_cache.npz"
    if cache_path.exists():
        with np.load(cache_path) as f:
            if int(f["key"]) == key:
                return {k: f[k] for k in f.files}

    painter = None
    images, masks, episode = [], [], []
    pb, pa, pd, pr, pe, pt, ps = [], [], [], [], [], [], []
    for e, path in enumerate(files):
        ep = load_episode(path)
        if painter is None:
            painter = _painter(ep["image_before"].shape[1], menagerie_dir)
        for w in range(len(ep["depth"])):
            for img, amount in ((ep["image_before"][w], ep["amount_before"][w]),
                                (ep["image_after"][w], ep["amount_after"][w])):
                images.append(img)
                masks.append(np.round(255 * painter.sample(amount.astype(np.float64))).astype(np.uint8))
                episode.append(e)
            pb.append(len(images) - 2)
            pa.append(len(images) - 1)
            pd.append(ep["depth"][w])
            pr.append(ep["removed_fraction"][w])
            pe.append(e)
            pt.append(ep["tau"])
            ps.append(ep["stain_index"][w])
    cache = {
        "images": np.stack(images), "masks": np.stack(masks), "episode": np.array(episode, dtype=np.int32),
        "pair_before": np.array(pb, dtype=np.int64), "pair_after": np.array(pa, dtype=np.int64),
        "pair_depth": np.array(pd, dtype=np.float32), "pair_removed": np.array(pr, dtype=np.float32),
        "pair_episode": np.array(pe, dtype=np.int32), "pair_tau": np.array(pt, dtype=np.float32),
        "pair_stain": np.array(ps, dtype=np.int16), "key": np.int64(key),
    }
    np.savez_compressed(cache_path, **cache)
    return cache


def merge_caches(a: dict, b: dict) -> tuple[dict, np.ndarray]:
    """Append frame cache b to a (frame and episode indices of b are offset). Returns the merged cache and
    the new indices of b's episodes."""
    f_off, e_off = len(a["images"]), int(a["episode"].max()) + 1
    shift = {"episode": e_off, "pair_episode": e_off, "pair_before": f_off, "pair_after": f_off}
    merged = {k: np.concatenate([a[k], b[k] + shift.get(k, 0)]) for k in a if k != "key"}
    return merged, np.arange(e_off, e_off + int(b["episode"].max()) + 1)


def episode_schedules(data_dir: str | Path) -> np.ndarray:
    """Data-collection schedule of every episode, in the frame cache's episode order (sorted file names)."""
    out = []
    for path in sorted(Path(data_dir).glob("episode_*.npz")):
        with np.load(path) as f:
            out.append(str(f["schedule"]) if "schedule" in f.files else "")
    return np.array(out)


def split_episodes(n_episodes: int, val_fraction: float = 0.1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train / validation split by episode (never by frame, so the two sets share no table)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_episodes)
    n_val = max(1, int(round(val_fraction * n_episodes)))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])
