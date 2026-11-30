"""Generate a dataset of wiping episodes in parallel (one worker process per CPU core).

Each episode: one table with tau ~ Uniform(TAU_RANGE) and N_STAINS random stains in a row; each stain
is wiped until less than CLEAN_THRESHOLD is left or MAX_WIPES_PER_STAIN wipes were used. Depths follow
one of the data-collection schedules (env/dataset.py: increasing 50 %, random 30 %, near-oracle 20 %),
consumed in order across the stains.
Episodes are written as data/<name>/episode_00000.npz ...; existing files are skipped, so an
interrupted run can be resumed by running the same command again. A summary (and manifest.json) is
written at the end.

Usage:
    python scripts/generate_dataset.py --episodes 2000 --out data/v1         # workers = CPU count - 2
    python scripts/generate_dataset.py --summary-only --out data/v1          # just re-print the summary
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.dataset import SCHEDULE_PROBS, episode_seeds, load_episode, run_episode, save_episode  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, N_STAINS, oracle_depth  # noqa: E402

_ENV = None  # one environment per worker process


def _init_worker(physics: str = "mujoco") -> None:
    global _ENV
    from env.physics_cache import make_env
    _ENV = make_env(physics)


def generate_one(index: int, base_seed: int, out_dir: str) -> tuple[int, float]:
    path = Path(out_dir) / f"episode_{index:05d}.npz"
    if path.exists():
        return index, 0.0
    t0 = time.perf_counter()
    plan = episode_seeds(index, base_seed)
    depths = plan["depths"]
    episode = run_episode(_ENV, plan["tau"], plan["stain_seeds"], lambda ctx: depths[len(ctx["history"])])
    tmp = path.with_suffix(".tmp.npz")
    save_episode(tmp, episode, schedule=plan["schedule"])
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written episode
    return index, time.perf_counter() - t0


def summarize(out_dir: Path) -> None:
    files = sorted(out_dir.glob("episode_*.npz"))
    if not files:
        print("No episodes found.")
        return
    rows = []
    for f in files:
        ep = load_episode(f)
        rows.append({
            "file": f.name, "tau": float(ep["tau"]), "schedule": ep["schedule"],
            "depths_cm": [round(100 * float(d), 3) for d in ep["depth"]],
            "stain_index": [int(k) for k in ep["stain_index"]],
            "removed_fraction": [round(float(r), 4) for r in ep["removed_fraction"]],
            "cleaned": [round(float(c), 4) for c in ep["cleaned"]],
            "total_force": round(float(ep["mean_force"].sum()), 2),
            "unsafe_wipes": int((ep["max_avg_force"] > F_MAX).sum()),
        })
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(rows, fh, indent=1)

    taus = np.array([r["tau"] for r in rows])
    depths = np.concatenate([r["depths_cm"] for r in rows])
    n_wipes = np.array([len(r["depths_cm"]) for r in rows])
    size_mb = sum(f.stat().st_size for f in files) / 2**20
    print(f"\n{len(rows)} episodes, {n_wipes.sum()} wipes ({n_wipes.mean():.1f} per episode), "
          f"{size_mb:.1f} MB in {out_dir}")
    print(f"tau: min {taus.min():.1f}, max {taus.max():.1f}, mean {taus.mean():.1f} N")
    print(f"depth: min {depths.min():.2f}, max {depths.max():.2f} cm; histogram (0.5 cm bins): "
          f"{np.histogram(depths, bins=np.arange(0, 3.01, 0.5))[0].tolist()}")
    print(f"{'schedule':<12} {'episodes':>9} {'stains cleaned':>15} {'wipes/episode':>14} {'unsafe wipes':>13} "
          f"{'mean score':>11}")
    for name in list(SCHEDULE_PROBS) + sorted({r["schedule"] for r in rows} - set(SCHEDULE_PROBS)):
        sub = [r for r in rows if r["schedule"] == name]
        if not sub:
            continue
        cleaned = np.array([c for r in sub for c in r["cleaned"]])
        score = np.mean([sum(r["cleaned"]) - LAMBDA_FORCE * r["total_force"] for r in sub])
        print(f"{name:<12} {len(sub):>9} {np.mean(cleaned > 0.9):>15.2f} "
              f"{np.mean([len(r['depths_cm']) for r in sub]):>14.1f} {sum(r['unsafe_wipes'] for r in sub):>13} "
              f"{score:>11.2f}")
    first = np.array([r["removed_fraction"][0] for r in rows])
    print(f"first wipe of the episode removed < 50 % in {np.mean(first < 0.5):.2f} of episodes")
    print(f"stains per episode: {N_STAINS}; score = stains cleaned - {LAMBDA_FORCE} * total force (N); "
          f"oracle depth tau = 4 N -> {100 * oracle_depth(4):.2f} cm, 16 N -> {100 * oracle_depth(16):.2f} cm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/v0")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--physics", choices=["mujoco", "cached"], default="mujoco",
                        help="mujoco: simulate every wipe; cached: precomputed physics (env/physics_cache.py)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.summary_only:
        todo = [i for i in range(args.episodes) if not (out / f"episode_{i:05d}.npz").exists()]
        print(f"Generating {len(todo)} of {args.episodes} episodes ({N_STAINS} stains each) "
              f"with {args.workers} workers into {out}")
        t0 = time.perf_counter()
        done = 0
        if args.physics == "cached":  # build once here, not in every worker
            from env.physics_cache import ensure_physics_cache
            print(f"Physics: cached ({ensure_physics_cache(workers=args.workers)})")
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(args.physics,)) as pool:
            futures = [pool.submit(generate_one, i, args.seed, str(out)) for i in todo]
            for fut in as_completed(futures):
                fut.result()
                done += 1
                if done % max(1, len(todo) // 20) == 0 or done == len(todo):
                    elapsed = time.perf_counter() - t0
                    eta = elapsed / done * (len(todo) - done)
                    print(f"  {done}/{len(todo)} episodes, {elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left",
                          flush=True)
    summarize(out)


if __name__ == "__main__":
    main()
