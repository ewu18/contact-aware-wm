"""Checks of the spatial task (env/patch_env.py) and of its physics cache (env/patch_cache.py).

Builds the patch cache if it is missing, then:
  1. coverage: with every patch wiped, every cell that can hold stain is touched by a stroke;
  2. spills and table tops: stain area, and how many materials lie under one spill;
  3. cache vs. MuJoCo on the same tables, spills and actions: bit-identical for depths on the cache
     grid, interpolation error for continuous depths;
  4. time per action;
and saves outputs/patch_env_demo.png (hidden tau map, images before / after two wipes, the action).

Usage:
    python scripts/check_patch_env.py                    # 0.1 mm cache, 24 actions
    python scripts/check_patch_env.py --actions 60 --workers 14
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.patch_cache import CachedPatchWipeEnv, ensure_patch_cache  # noqa: E402
from env.patch_env import PatchWipeEnv, TableTop, random_spill  # noqa: E402
from env.physics_cache import _SPAWN, DEPTH_STEP  # noqa: E402

_W = {}


def _init(step: float) -> None:
    _W["real"] = PatchWipeEnv()
    _W["cached"] = CachedPatchWipeEnv(step=step)


def compare_action(job: tuple) -> dict:
    action, tau_seed, stain_seed = job
    out = {}
    for name in ("real", "cached"):
        env = _W[name]
        env.reset(tau_seed=tau_seed, stain_seed=stain_seed)
        t0 = time.perf_counter()
        image, info = env.step(action)
        out[name] = (image, info, time.perf_counter() - t0)
    (im_r, a, t_r), (im_c, b, t_c) = out["real"], out["cached"]
    exact = (np.array_equal(a["amount_after"], b["amount_after"]) and np.array_equal(im_r, im_c)
             and a["removed_fraction"] == b["removed_fraction"] and a["mean_force"] == b["mean_force"]
             and a["max_avg_force"] == b["max_avg_force"])
    return {"exact": exact, "strokes": a["n_strokes"],
            "d_removed": abs(a["removed_fraction"] - b["removed_fraction"]),
            "d_force": abs(a["mean_force"] - b["mean_force"]),
            "d_peak": abs(a["max_avg_force"] - b["max_avg_force"]),
            "d_amount": float(np.max(np.abs(a["amount_after"] - b["amount_after"]))),
            "pixels_differ": int(np.any(im_r != im_c, axis=-1).sum()),
            "t_real": t_r, "t_cached": t_c}


def demo_figure(step: float, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    env = CachedPatchWipeEnv(step=step)
    image0 = env.reset(tau_seed=4, stain_seed=12)
    first = np.full(env.n_patches, 0.019)
    image1, info1 = env.step(first)
    left = info1["amount_after"]
    second = np.array([0.025 if left[env.patch_index == p].sum() > 0.02 * left.sum() else 0.0
                       for p in range(env.n_patches)])
    image2, info2 = env.step(second)
    fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
    ax[0].imshow(env.tau_map, vmin=4, vmax=16, cmap="viridis")
    ax[0].set_title("hidden tau per material (4-16 N), grid frame")
    ax[1].imshow(image0)
    ax[1].set_title("image before")
    ax[2].imshow(image1)
    ax[2].set_title(f"after wipe 1: 1.9 cm everywhere\nremoved {info1['removed_fraction']:.2f}, force {info1['mean_force']:.1f} N")
    ax[3].imshow(env.action_image(second) * 100, vmin=0, vmax=3, cmap="magma")
    ax[3].set_title("wipe 2: depth per patch (0 or 2.5 cm), grid frame")
    ax[4].imshow(image2)
    ax[4].set_title(f"after wipe 2: {info2['n_strokes']} of {env.n_patches} patches\n"
                    f"removed {info2['removed_fraction']:.2f}, force {info2['mean_force']:.1f} N")
    ax[5].imshow(info1["amount_after"], vmin=0, vmax=1, cmap="gray_r")
    ax[5].set_title("stain left after wipe 1, grid frame")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actions", type=int, default=24, help="actions compared with MuJoCo (half on grid depths)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--step", type=float, default=DEPTH_STEP, help="cache grid step (m); for testing only")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    path = ensure_patch_cache(args.step, args.workers)
    print(f"Patch physics cache: {path}\n")
    ok = True

    # 1. coverage, from the cached contact times at 1.5 cm
    depths = np.load(path / "depths.npy")
    k = int(np.argmin(np.abs(depths - 0.015)))
    n_patches = len(list(path.glob("contact_time_*.npy")))
    with ProcessPoolExecutor(max_workers=1, mp_context=_SPAWN) as pool:
        n_lines, n_segments, n, margin, crops, full_contact, cells, center, half = pool.submit(_layout).result()
    passes = np.zeros((n, n), dtype=int)
    for p in range(n_patches):
        passes[crops[p]] += np.load(path / f"contact_time_{p:02d}.npy", mmap_mode="r")[k] >= full_contact
    inner = passes[margin:n - margin, margin:n - margin]
    print(f"1. Coverage ({n_lines} x {n_segments} patches, all wiped): {(inner == 0).sum()} of {inner.size} stain-area "
          f"cells without a full-strength stroke; wiped once {np.mean(inner == 1):.2f}, twice {np.mean(inner == 2):.2f}, "
          f"more {np.mean(inner > 2):.2f}")
    ok &= (inner == 0).sum() == 0

    # 2. spills and tau maps
    area, regions = [], []
    for s in range(300):
        spill = random_spill(n, np.random.default_rng([args.seed, s]), margin)
        table = TableTop(np.random.default_rng([args.seed, 10_000 + s]), center, half)
        area.append(np.mean(spill > 0.05))
        regions.append(len(np.unique(table.material(cells)[spill > 0.5])))
    regions = np.array(regions)
    print(f"2. Spills (300): area {np.mean(area):.2f} of the workspace (min {np.min(area):.2f}, max {np.max(area):.2f}); "
          f"materials under a spill: one {np.mean(regions == 1):.2f}, two {np.mean(regions == 2):.2f}, "
          f"three {np.mean(regions == 3):.2f}")

    # 3. cache vs. MuJoCo
    rng = np.random.default_rng(args.seed)
    n_on = args.actions // 2
    jobs = []
    for i in range(args.actions):
        if i < n_on:
            d = rng.choice(depths[(depths >= 0.003)], n_patches)
        else:
            d = rng.uniform(0.003, 0.03, n_patches)
        d = np.where(rng.random(n_patches) < 0.3, 0.0, d)        # skip about 30 % of the patches
        jobs.append((d, int(rng.integers(1_000_000)), int(rng.integers(1_000_000))))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.step,),
                             mp_context=_SPAWN) as pool:
        res = list(pool.map(compare_action, jobs))
    on, off = res[:n_on], res[n_on:]
    print(f"3. Cache vs. MuJoCo ({args.actions} actions, {np.mean([r['strokes'] for r in res]):.1f} strokes each, "
          f"compared in {(time.perf_counter() - t0) / 60:.1f} min):")
    n_exact = sum(r["exact"] for r in on)
    print(f"     depths on the cache grid: {n_exact}/{len(on)} bit-identical (removal, forces, stain after, image)")
    ok &= n_exact == len(on)
    if off:
        col = lambda key: np.array([r[key] for r in off])
        print(f"     continuous depths ({len(off)}), max |cached - MuJoCo|: removed fraction {col('d_removed').max():.2e}, "
              f"stain per cell {col('d_amount').max():.2e}, force {col('d_force').max():.4f} N, "
              f"0.5 s peak {col('d_peak').max():.4f} N, pixels {col('pixels_differ').max()} of {128 * 128}")
        ok &= col("d_removed").max() < 2e-3

    t_r = np.median([r["t_real"] for r in res])
    t_c = np.median([r["t_cached"] for r in res])
    print(f"4. Time per action (median, one core): MuJoCo {t_r:.2f} s, cached {1000 * t_c:.1f} ms ({t_r / t_c:.0f}x faster)")

    with ProcessPoolExecutor(max_workers=1, mp_context=_SPAWN) as pool:
        pool.submit(demo_figure, args.step, Path("outputs") / "patch_env_demo.png").result()
    print("\nSaved outputs/patch_env_demo.png")
    print("\nPASS" if ok else "\nFAIL")


def _layout() -> tuple:
    env = PatchWipeEnv()
    margin = int(np.ceil(env.scene.pad_radius / env.stain_cfg.resolution))
    cells = np.stack(env.field.cell_centers(), axis=-1)
    return (env.n_lines, env.n_segments, env.field.n, margin, env.crops, env.patch_cfg.contact_ramp[1],
            cells, env.scene.workspace_center_xy, env.scene.workspace_half_size)


if __name__ == "__main__":
    main()
