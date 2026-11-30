"""Precomputed stroke physics for PatchWipeEnv: one MuJoCo stroke per (patch, depth), interpolated in depth.

Every stroke starts from the reset arm state and only its own patch and depth enter the simulation
(the stain and the tau map are bookkeeping applied afterwards), so a stroke's physics is a function of
(patch, depth) alone. The cache stores, for each patch and each depth d = 0, 0.1 mm, ..., 3 cm:

    force_time, contact_time   on the stroke's crop of the stain grid, while sliding   (N s, s)
    slide_force                mean contact force while sliding                         (N)
    max_avg_force              largest 0.5 s moving average of the contact force        (N)
    other_contacts             contacts other than pad-table, summed over the stroke

18 patches x 301 depths = 5418 strokes (a few minutes on all cores, about 240 MB under cache/). A cached
stroke is exact on a grid depth and linearly interpolated between the two neighbouring depths
otherwise; the removal rule, the cost and the rendering are the code of PatchWipeEnv. The directory
name is a hash of everything that determines the physics (see env/physics_cache.py), plus the patch
layout and env/patch_env.py, so any change triggers a rebuild.

    from env.patch_cache import ensure_patch_cache, make_patch_env
    ensure_patch_cache()                 # in the main process, before starting workers
    env = make_patch_env("cached")       # make_patch_env("mujoco") gives PatchWipeEnv
"""

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from env.patch_env import PatchWipeEnv
from env.physics_cache import _SPAWN, DEPTH_STEP, PHYSICS_SOURCES, cache_depths

CACHE_ROOT = Path(__file__).resolve().parents[1] / "cache" / "patch_physics"
FORMAT_VERSION = 1
_SCALARS = ["slide_force", "max_avg_force", "other_contacts"]


def patch_physics_hash(env: PatchWipeEnv, step: float = DEPTH_STEP) -> str:
    h = hashlib.sha256()
    h.update(f"patch format {FORMAT_VERSION}; mujoco {mujoco.__version__}; step {step!r}".encode())
    buf = np.zeros(mujoco.mj_sizeModel(env.model), dtype=np.uint8)
    mujoco.mj_saveModel(env.model, None, buf)
    h.update(buf.tobytes())
    cfg = asdict(env.cfg)
    cfg.pop("image_size")
    h.update(json.dumps([cfg, asdict(env.patch_cfg)], sort_keys=True).encode())
    h.update(repr((env.stain_cfg.resolution, env.stain_cfg.contact_gap, env.field.n,
                   env.field.origin.tolist())).encode())
    h.update(np.asarray(env.strokes, dtype=np.float64).tobytes())
    for name in PHYSICS_SOURCES + ["patch_env.py"]:
        h.update((Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# ----- building -----

_BUILD_ENV = None


def _build_init() -> None:
    global _BUILD_ENV
    _BUILD_ENV = PatchWipeEnv()


def _build_one(job: tuple) -> dict:
    p, depth = job
    return _BUILD_ENV._stroke_physics(int(p), float(depth))


def _describe_fresh_env(step: float) -> tuple[str, int]:
    env = PatchWipeEnv()
    return patch_physics_hash(env, step), env.n_patches


def build_patch_cache(step: float = DEPTH_STEP, workers: int | None = None, verbose: bool = True) -> Path:
    """Run one MuJoCo stroke per (patch, cached depth) in parallel and write the cache directory."""
    with ProcessPoolExecutor(max_workers=1, mp_context=_SPAWN) as pool:   # no renderer in this process
        key, n_patches = pool.submit(_describe_fresh_env, step).result()
    target = CACHE_ROOT / key
    if (target / "meta.json").exists():
        return target
    depths = cache_depths(step)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    total = n_patches * len(depths)
    if verbose:
        print(f"Building the patch physics cache {key}: {total} MuJoCo strokes ({n_patches} patches x "
              f"{len(depths)} depths, d = 0 to {100 * depths[-1]:.1f} cm every {1000 * step:.1f} mm) "
              f"with {workers} workers")
    tmp = CACHE_ROOT / f"{key}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    scalars = {name: np.zeros((n_patches, len(depths))) for name in _SCALARS}
    jobs = [(p, d) for p in range(n_patches) for d in depths]      # patch by patch, depths in order
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_build_init, mp_context=_SPAWN) as pool:
        for k, row in enumerate(pool.map(_build_one, jobs, chunksize=4)):
            p, i = divmod(k, len(depths))
            rows.append(row)
            for name in _SCALARS:
                scalars[name][p, i] = row[name]
            if i == len(depths) - 1:                                # this patch is complete: write it
                np.save(tmp / f"force_time_{p:02d}.npy", np.stack([r["force_time"] for r in rows]))
                np.save(tmp / f"contact_time_{p:02d}.npy", np.stack([r["contact_time"] for r in rows]))
                rows = []
            if verbose and ((k + 1) % max(1, total // 20) == 0 or k + 1 == total):
                el = time.perf_counter() - t0
                print(f"  {k + 1}/{total} strokes, {el / 60:.1f} min elapsed, "
                      f"~{el / (k + 1) * (total - k - 1) / 60:.1f} min left")
    np.save(tmp / "depths.npy", depths)
    for name in _SCALARS:
        np.save(tmp / f"{name}.npy", scalars[name])
    meta = {"hash": key, "step": step, "n_depths": len(depths), "n_patches": n_patches,
            "mujoco": mujoco.__version__, "build_minutes": round((time.perf_counter() - t0) / 60, 2)}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    try:
        tmp.rename(target)
    except OSError:                                                 # built concurrently: keep theirs
        shutil.rmtree(tmp, ignore_errors=True)
    if verbose:
        print(f"Saved {target} ({meta['build_minutes']} min)")
    return target


def ensure_patch_cache(step: float = DEPTH_STEP, workers: int | None = None) -> Path:
    """Path of the patch cache for the current physics, building it first if it is missing."""
    return build_patch_cache(step, workers)


# ----- using -----

class PatchPhysicsCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        meta = json.loads((self.path / "meta.json").read_text())
        self.step = float(meta["step"])
        self.depths = np.load(self.path / "depths.npy")
        n = int(meta["n_patches"])
        # memory-mapped: worker processes share the pages instead of each holding a copy
        self.force_time = [np.load(self.path / f"force_time_{p:02d}.npy", mmap_mode="r") for p in range(n)]
        self.contact_time = [np.load(self.path / f"contact_time_{p:02d}.npy", mmap_mode="r") for p in range(n)]
        self.scalars = {name: np.load(self.path / f"{name}.npy") for name in _SCALARS}

    def lookup(self, p: int, depth: float) -> dict:
        """Physics of stroke p at this depth: exact on a grid depth, linear interpolation otherwise."""
        x = (depth - self.depths[0]) / self.step
        n = len(self.depths)
        if not -1e-6 <= x <= n - 1 + 1e-6:
            raise ValueError(f"depth {100 * depth:.3f} cm is outside the cached range "
                             f"{100 * self.depths[0]:.1f}-{100 * self.depths[-1]:.1f} cm")
        i = int(round(x))
        if abs(x - i) < 1e-6:
            i0, i1, w = i, i, 0.0
        else:
            i0 = int(np.floor(x))
            i1, w = i0 + 1, x - i0
        lerp = lambda a: a[i0] if w == 0.0 else (1.0 - w) * a[i0] + w * a[i1]
        return {"force_time": np.array(lerp(self.force_time[p])),
                "contact_time": np.array(lerp(self.contact_time[p])),
                "slide_force": float(lerp(self.scalars["slide_force"][p])),
                "max_avg_force": float(lerp(self.scalars["max_avg_force"][p])),
                "other_contacts": int(round(float(lerp(self.scalars["other_contacts"][p]))))}


class CachedPatchWipeEnv(PatchWipeEnv):
    """PatchWipeEnv whose strokes come from the patch cache instead of MuJoCo (same images and info)."""

    def __init__(self, *args, step: float = DEPTH_STEP, **kwargs):
        super().__init__(*args, **kwargs)
        path = CACHE_ROOT / patch_physics_hash(self, step)
        if not (path / "meta.json").exists():
            raise FileNotFoundError(f"no patch physics cache at {path}: call env.patch_cache.ensure_patch_cache() "
                                    f"first (or run scripts/check_patch_env.py)")
        self.cache = PatchPhysicsCache(path)

    def _stroke_physics(self, p: int, depth: float) -> dict:
        return self.cache.lookup(p, depth)


def make_patch_env(physics: str = "cached", **kwargs) -> PatchWipeEnv:
    """CachedPatchWipeEnv ("cached") or PatchWipeEnv ("mujoco")."""
    if physics == "cached":
        return CachedPatchWipeEnv(**kwargs)
    if physics == "mujoco":
        return PatchWipeEnv(**kwargs)
    raise ValueError(f"unknown physics: {physics!r} (use 'cached' or 'mujoco')")
