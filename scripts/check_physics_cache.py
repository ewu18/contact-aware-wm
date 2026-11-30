"""Check the physics cache against MuJoCo on the same tables, stains and depths.

Builds the cache if it is missing, then compares, with identical seeds:
  1. single wipes ON grid nodes (the planners' depths): must be bit-identical to MuJoCo;
  2. single wipes BETWEEN grid nodes (continuous depths, e.g. Diffusion Policy): interpolation error;
  3. whole episodes with the data-collection depth schedules (continuous depths, three stains, the
     stopping rule): episode score and number of wipes;
and times one MuJoCo wipe against one cached wipe.

Usage:
    python scripts/check_physics_cache.py                   # 0.1 mm cache; 40 wipes + 40 episodes
    python scripts/check_physics_cache.py --episodes 100 --workers 14
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.dataset import episode_seeds, run_episode  # noqa: E402
from env.physics_cache import DEPTH_STEP, CachedWipeEnv, cache_depths, ensure_physics_cache  # noqa: E402
from env.task import LAMBDA_FORCE, TAU_RANGE, episode_score  # noqa: E402
from env.wipe_env import WipeEnv  # noqa: E402

_W = {}


def _init(step: float) -> None:
    _W["real"] = WipeEnv()
    _W["cached"] = CachedWipeEnv(step=step)


def compare_wipe(job: tuple) -> dict:
    depth, tau, stain_seed = job
    out = {}
    for name in ("real", "cached"):
        env = _W[name]
        env.reset(tau=tau, stain_seed=stain_seed)
        t0 = time.perf_counter()
        image, info = env.step(depth)
        out[name] = (image, info, time.perf_counter() - t0)
    (im_r, a, t_r), (im_c, b, t_c) = out["real"], out["cached"]
    stained = a["amount_before"] > 0.01
    touched = stained & (a["contact_time"] > 0) & (b["contact_time"] > 0)
    exact = (np.array_equal(a["amount_after"], b["amount_after"]) and np.array_equal(im_r, im_c)
             and a["removed_fraction"] == b["removed_fraction"] and a["mean_force"] == b["mean_force"]
             and a["max_avg_force"] == b["max_avg_force"])
    return {"depth": depth, "tau": tau, "exact": exact,
            "d_removed": abs(a["removed_fraction"] - b["removed_fraction"]),
            "d_mean_force": abs(a["mean_force"] - b["mean_force"]),
            "d_peak": abs(a["max_avg_force"] - b["max_avg_force"]),
            "d_cell_force": float(np.max(np.abs(a["pass_force"][touched] - b["pass_force"][touched])))
            if touched.any() else 0.0,
            "d_amount": float(np.max(np.abs(a["amount_after"] - b["amount_after"]))),
            "pixels_differ": int(np.any(im_r != im_c, axis=-1).sum()),
            "t_real": t_r, "t_cached": t_c}


def compare_episode(index: int) -> dict:
    plan = episode_seeds(index, 777)   # not the training seed (0) or the test seed
    depths = plan["depths"]
    res = {}
    for name in ("real", "cached"):
        ep = run_episode(_W[name], plan["tau"], plan["stain_seeds"], lambda ctx: depths[len(ctx["history"])])
        total_force = sum(r["mean_force"] for r in ep["records"])
        res[name] = (episode_score(ep["cleaned"], total_force), len(ep["records"]),
                     [r["depth"] for r in ep["records"]])
    (s_r, n_r, d_r), (s_c, n_c, d_c) = res["real"], res["cached"]
    return {"index": index, "schedule": plan["schedule"], "score_real": s_r, "score_cached": s_c,
            "d_score": abs(s_r - s_c), "same_wipes": n_r == n_c and d_r == d_c}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wipes", type=int, default=40, help="single wipes (half on grid nodes, half between)")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--step", type=float, default=DEPTH_STEP, help="cache grid step (m); for testing only")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    path = ensure_physics_cache(args.step, args.workers)
    print(f"Physics cache: {path}\n")

    rng = np.random.default_rng(args.seed)
    grid = cache_depths(args.step)
    n_on = args.wipes // 2
    on = rng.choice(grid[(grid >= 0.003) & (grid <= 0.03)], n_on, replace=False)
    off = rng.uniform(0.003, 0.03, args.wipes - n_on)
    jobs = [(float(d), float(rng.uniform(*TAU_RANGE)), int(rng.integers(1_000_000))) for d in np.concatenate([on, off])]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.step,)) as pool:
        wipes = list(pool.map(compare_wipe, jobs))
        episodes = list(pool.map(compare_episode, range(args.episodes)))
    print(f"(compared in {(time.perf_counter() - t0) / 60:.1f} min with {args.workers} workers)\n")

    ok = True
    on_w, off_w = wipes[:n_on], wipes[n_on:]
    n_exact = sum(w["exact"] for w in on_w)
    print(f"1. Wipes on grid nodes: {n_exact}/{len(on_w)} bit-identical to MuJoCo "
          f"(removal, forces, stain after, image)")
    ok &= n_exact == len(on_w)

    if off_w:
        col = lambda k: np.array([w[k] for w in off_w])
        print(f"2. Wipes between grid nodes ({len(off_w)}), max |cached - MuJoCo|:")
        print(f"     removed fraction {col('d_removed').max():.2e}   stain amount per cell {col('d_amount').max():.2e}")
        print(f"     mean force {col('d_mean_force').max():.4f} N   0.5 s peak force {col('d_peak').max():.4f} N   "
              f"per-cell force on the stain {col('d_cell_force').max():.3f} N")
        print(f"     image pixels that differ: max {col('pixels_differ').max()} of {128 * 128}")
        ok &= col("d_removed").max() < 1e-3

    if episodes:
        d = np.array([e["d_score"] for e in episodes])
        same = sum(e["same_wipes"] for e in episodes)
        mean_real = np.mean([e["score_real"] for e in episodes])
        mean_cached = np.mean([e["score_cached"] for e in episodes])
        print(f"3. Episodes ({len(episodes)}, data-collection schedules, lambda = {LAMBDA_FORCE}):")
        print(f"     mean score MuJoCo {mean_real:+.4f}, cached {mean_cached:+.4f}; "
              f"|difference| per episode: mean {d.mean():.2e}, max {d.max():.2e}")
        print(f"     same wipes (count and depths) in {same}/{len(episodes)} episodes")
        ok &= d.max() < 1e-2 and same >= 0.95 * len(episodes)

    t_r = np.median([w["t_real"] for w in wipes])
    t_c = np.median([w["t_cached"] for w in wipes])
    print(f"\nTime per wipe (median, one core): MuJoCo {t_r:.2f} s, cached {1000 * t_c:.1f} ms "
          f"({t_r / t_c:.0f}x faster)")
    print("\nPASS" if ok else "\nFAIL")


if __name__ == "__main__":
    main()
