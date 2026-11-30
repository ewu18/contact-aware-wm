"""Precomputed wipe physics: one MuJoCo wipe per depth on a fine grid, linear interpolation in between.

Why this is exact enough. Without physical parking, every wipe starts from the same reset arm state
and follows the same zig-zag path; the stain is only a grid that records force * dt and dt under the
pad, and tau only enters the removal sigmoid after the wipe. So everything the physics produces is a
function of the depth d alone:

    force_time[i, j]    integral of the contact force while the pad covers cell (i, j)   (N s)
    contact_time[i, j]  time the pad covers cell (i, j)                                    (s)
    max_avg_force       largest 0.5 s moving average of the contact force (safety check)   (N)
    other_contacts      contacts other than pad-table, summed over the wipe
    sim_time            simulated time with the pad on the table                           (s)

The cache stores these for d = 0, 0.1 mm, ..., 3 cm (301 wipes, about 110 MB in float64). A cached
step takes them at the requested depth (exact on a grid node, linear interpolation between the two
neighbouring nodes otherwise) and then runs the same removal rule, statistics and rendering as the
MuJoCo step. The world-model planners choose depths on a 0.05 cm grid, which are grid nodes here.
Force-time and contact time are interpolated separately and divided afterwards, so cells at the edge
of the pad's path (touched at one depth, not at the next) need no special case.

The cache is only valid for the physics it was built with. Its directory name is a hash of the
compiled MuJoCo model (scene, sponge, gains in the model, time step), the wipe configuration, the
stain grid geometry, the MuJoCo version and the source of the physics modules (controller, contact,
scene, stain accumulation, wipe loop); any change gives a new hash and a rebuild (1-3 minutes with
all cores). Physical parking carries the arm state from wipe to wipe, so it always uses MuJoCo.

    from env.physics_cache import make_env, ensure_physics_cache
    ensure_physics_cache()          # in the main process, before starting workers (builds if missing)
    env = make_env("cached")        # same interface as WipeEnv; make_env("mujoco") gives WipeEnv
"""

import hashlib
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from env.task import DEPTH_RANGE
from env.wipe_env import WipeConfig, WipeEnv

CACHE_ROOT = Path(__file__).resolve().parents[1] / "cache" / "physics"
DEPTH_STEP = 1e-4                  # m (0.1 mm) between cached depths
FORMAT_VERSION = 1
PHYSICS_SOURCES = ["scene.py", "controller.py", "contact.py", "stain.py", "wipe_env.py"]
_SPAWN = multiprocessing.get_context("spawn")   # fresh worker processes (see current_physics_hash)


def physics_hash(env: WipeEnv, step: float = DEPTH_STEP) -> str:
    """Hash of everything that determines a wipe's physics (see module doc)."""
    h = hashlib.sha256()
    h.update(f"format {FORMAT_VERSION}; mujoco {mujoco.__version__}; step {step!r}".encode())
    buf = np.zeros(mujoco.mj_sizeModel(env.model), dtype=np.uint8)
    mujoco.mj_saveModel(env.model, None, buf)   # binary model: geometry, masses, contacts, options, dt
    h.update(buf.tobytes())
    cfg = asdict(env.cfg)
    cfg.pop("image_size")                         # rendering only
    h.update(json.dumps(cfg, sort_keys=True).encode())
    h.update(repr((env.stain_cfg.resolution, env.stain_cfg.contact_gap, env.field.n,
                   env.field.origin.tolist())).encode())
    h.update(np.asarray(env.waypoints, dtype=np.float64).tobytes())
    for name in PHYSICS_SOURCES:                  # code changes count too (line endings normalized)
        h.update((Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def cache_depths(step: float = DEPTH_STEP) -> np.ndarray:
    lo, hi = DEPTH_RANGE
    n = int(round((hi - lo) / step)) + 1
    return lo + step * np.arange(n)


# ----- building -----

_BUILD_ENV = None


def _build_init() -> None:
    global _BUILD_ENV
    _BUILD_ENV = WipeEnv()


def _build_one(depth: float) -> dict:
    env = _BUILD_ENV
    env.reset(tau=10.0, amount=np.zeros((env.field.n, env.field.n)))  # stain and tau do not matter
    phys = env._simulate(float(depth))
    out = {"force_time": env.field.force_time.copy(), "contact_time": env.field.contact_time.copy(), **phys}
    env.field.reset_accumulators()
    return out


def _hash_of_fresh_env(step: float) -> str:
    return physics_hash(WipeEnv(), step)


def current_physics_hash(step: float = DEPTH_STEP) -> str:
    """physics_hash of a default WipeEnv, computed in a separate process.

    The calling process never creates a MuJoCo renderer this way: an OpenGL (EGL) context made before
    a fork hangs the forked workers on Linux, and the scripts start their workers after this call.
    """
    with ProcessPoolExecutor(max_workers=1, mp_context=_SPAWN) as pool:
        return pool.submit(_hash_of_fresh_env, step).result()


def build_physics_cache(step: float = DEPTH_STEP, workers: int | None = None, verbose: bool = True) -> Path:
    """Run one MuJoCo wipe per cached depth (in parallel) and write the cache directory."""
    key = current_physics_hash(step)
    target = CACHE_ROOT / key
    if (target / "meta.json").exists():
        return target
    depths = cache_depths(step)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    if verbose:
        print(f"Building the physics cache {key}: {len(depths)} MuJoCo wipes "
              f"(d = 0 to {100 * depths[-1]:.1f} cm every {1000 * step:.1f} mm) with {workers} workers")
    t0 = time.perf_counter()
    rows = [None] * len(depths)
    with ProcessPoolExecutor(max_workers=workers, initializer=_build_init, mp_context=_SPAWN) as pool:
        for k, row in enumerate(pool.map(_build_one, depths, chunksize=1)):
            rows[k] = row
            if verbose and ((k + 1) % 25 == 0 or k + 1 == len(depths)):
                el = time.perf_counter() - t0
                print(f"  {k + 1}/{len(depths)} wipes, {el / 60:.1f} min elapsed, "
                      f"~{el / (k + 1) * (len(depths) - k - 1) / 60:.1f} min left")

    tmp = CACHE_ROOT / f"{key}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "depths.npy", depths)
    np.save(tmp / "force_time.npy", np.stack([r["force_time"] for r in rows]))
    np.save(tmp / "contact_time.npy", np.stack([r["contact_time"] for r in rows]))
    np.save(tmp / "max_avg_force.npy", np.array([r["max_avg_force"] for r in rows]))
    np.save(tmp / "other_contacts.npy", np.array([r["other_contacts"] for r in rows], dtype=np.int64))
    np.save(tmp / "sim_time.npy", np.array([r["sim_time"] for r in rows]))
    meta = {"hash": key, "step": step, "n_depths": len(depths), "mujoco": mujoco.__version__,
            "build_minutes": round((time.perf_counter() - t0) / 60, 2)}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    try:
        tmp.rename(target)                      # atomic: a crash never leaves a half-written cache
    except OSError:                             # built concurrently by another process: keep theirs
        shutil.rmtree(tmp, ignore_errors=True)
    if verbose:
        print(f"Saved {target} ({meta['build_minutes']} min)")
    return target


def ensure_physics_cache(step: float = DEPTH_STEP, workers: int | None = None) -> Path:
    """Path of the cache for the current physics, building it first if it is missing."""
    return build_physics_cache(step, workers)


# ----- using -----

class PhysicsCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        meta = json.loads((self.path / "meta.json").read_text())
        self.step = float(meta["step"])
        self.depths = np.load(self.path / "depths.npy")
        # memory-mapped: worker processes share the pages instead of each holding a copy
        self.force_time = np.load(self.path / "force_time.npy", mmap_mode="r")
        self.contact_time = np.load(self.path / "contact_time.npy", mmap_mode="r")
        self.max_avg_force = np.load(self.path / "max_avg_force.npy")
        self.other_contacts = np.load(self.path / "other_contacts.npy")
        self.sim_time = np.load(self.path / "sim_time.npy")

    def lookup(self, depth: float) -> dict:
        """Physics of a wipe at this depth: exact on a grid node, linear interpolation otherwise."""
        x = (depth - self.depths[0]) / self.step
        n = len(self.depths)
        if not -1e-6 <= x <= n - 1 + 1e-6:
            raise ValueError(f"depth {100 * depth:.3f} cm is outside the cached range "
                             f"{100 * self.depths[0]:.1f}-{100 * self.depths[-1]:.1f} cm")
        i = int(round(x))
        if abs(x - i) < 1e-6:                   # on a grid node (float rounding of e.g. 0.015 / 1e-4)
            i0, i1, w = i, i, 0.0
        else:
            i0 = int(np.floor(x))
            i1, w = i0 + 1, x - i0
        lerp = lambda a: a[i0] if w == 0.0 else (1.0 - w) * a[i0] + w * a[i1]
        return {"force_time": np.array(lerp(self.force_time)),
                "contact_time": np.array(lerp(self.contact_time)),
                "max_avg_force": float(lerp(self.max_avg_force)),
                "other_contacts": int(round(float(lerp(self.other_contacts.astype(float))))),
                "sim_time": float(lerp(self.sim_time))}


class CachedWipeEnv(WipeEnv):
    """WipeEnv whose wipes come from the physics cache instead of MuJoCo (same images and info)."""

    def __init__(self, *args, step: float = DEPTH_STEP, **kwargs):
        super().__init__(*args, **kwargs)
        if self.cfg.physical_park:
            raise ValueError("physical parking carries the arm state between wipes: use WipeEnv")
        path = CACHE_ROOT / physics_hash(self, step)
        if not (path / "meta.json").exists():
            raise FileNotFoundError(f"no physics cache at {path}: call env.physics_cache.ensure_physics_cache() "
                                    f"first (or run scripts/check_physics_cache.py)")
        self.cache = PhysicsCache(path)

    def _simulate(self, depth: float) -> dict:
        phys = self.cache.lookup(float(depth))
        self.field.force_time = phys.pop("force_time")
        self.field.contact_time = phys.pop("contact_time")
        return phys


def make_env(physics: str = "mujoco", **kwargs) -> WipeEnv:
    """WipeEnv ("mujoco") or CachedWipeEnv ("cached")."""
    if physics == "mujoco":
        return WipeEnv(**kwargs)
    if physics == "cached":
        return CachedWipeEnv(**kwargs)
    raise ValueError(f"unknown physics: {physics!r} (use 'mujoco' or 'cached')")
