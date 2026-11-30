"""Generate a dataset of spatial-task episodes in parallel (cached physics by default).

Each episode: one table (hidden tau map), three spills, up to four wipes per spill, with one of the
data-collection schedules of env/patch_dataset.py (probe 40 %, random 30 %, uniform 15 %,
near_oracle 15 %); every wipe is labelled with the oracle actions for its state. Episodes are written
as <out>/episode_00000.npz ...; existing files are skipped, so an interrupted run resumes with the
same command. A summary and manifest.json are written at the end.

Usage:
    python scripts/generate_patch_dataset.py --episodes 4000 --out data/patch_v1
    python scripts/generate_patch_dataset.py --summary-only --out data/patch_v1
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
from env.patch_dataset import (collect_patch_episode, load_patch_episode, patch_episode_plan,  # noqa: E402
                               save_patch_episode)
from env.physics_cache import _SPAWN, DEPTH_STEP  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, episode_score  # noqa: E402

_ENV = None


def _init_worker(physics: str, step: float) -> None:
    global _ENV
    from env.patch_cache import CachedPatchWipeEnv
    from env.patch_env import PatchWipeEnv
    _ENV = CachedPatchWipeEnv(step=step) if physics == "cached" else PatchWipeEnv()


def generate_one(index: int, base_seed: int, out_dir: str) -> int:
    path = Path(out_dir) / f"episode_{index:05d}.npz"
    if path.exists():
        return index
    plan = patch_episode_plan(index, base_seed)
    episode = collect_patch_episode(_ENV, plan)
    tmp = path.with_suffix(".tmp.npz")
    save_patch_episode(tmp, episode, schedule=plan["schedule"])
    os.replace(tmp, path)   # atomic: a crash never leaves a half-written episode
    return index


def summarize(out_dir: Path) -> None:
    files = sorted(out_dir.glob("episode_*.npz"))
    if not files:
        print("No episodes found.")
        return
    rows, depths, skipped_stained, wiped_clean, regions = [], [], [], [], []
    for f in files:
        ep = load_patch_episode(f)
        action = ep["action"]
        total_force = float(ep["mean_force"].sum())
        rows.append({"file": f.name, "schedule": ep["schedule"], "wipes": int(len(action)),
                     "cleaned": [round(float(c), 4) for c in ep["cleaned"]],
                     "removed_fraction": [round(float(r), 4) for r in ep["removed_fraction"]],
                     "strokes": [int(k) for k in ep["n_strokes"]],
                     "total_force": round(total_force, 2),
                     "unsafe_wipes": int((ep["max_avg_force"] > F_MAX).sum()),
                     "score": round(episode_score(ep["cleaned"], total_force), 4),
                     "taus": [round(float(t), 2) for t in np.unique(ep["tau_map"])]})
        depths.append(action[action > 0])
        wanted = ep["oracle_d95"] > 0             # patches an oracle would wipe = patches with stain
        skipped_stained.append(np.mean(action[wanted] == 0) if wanted.any() else 0.0)
        wiped_clean.append(np.mean(action[~wanted] > 0) if (~wanted).any() else 0.0)
        regions.append(len(np.unique(ep["tau_map"])))
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(rows, fh, indent=1)

    depths = np.concatenate(depths) * 100
    wipes = np.array([r["wipes"] for r in rows])
    size_mb = sum(f.stat().st_size for f in files) / 2**20
    print(f"\n{len(rows)} episodes, {wipes.sum()} wipes ({wipes.mean():.1f} per episode), "
          f"{len(depths)} strokes, {size_mb:.1f} MB in {out_dir}")
    print(f"tau regions per table: two {np.mean(np.array(regions) == 2):.2f}, three {np.mean(np.array(regions) == 3):.2f}")
    print(f"stroke depths (cm): histogram in 0.5 cm bins {np.histogram(depths, bins=np.arange(0, 3.01, 0.5))[0].tolist()}")
    print(f"stained patches skipped: {np.mean(skipped_stained):.2f}; clean patches wiped: {np.mean(wiped_clean):.2f}")
    print(f"{'schedule':<12} {'episodes':>9} {'cleaned/spill':>14} {'wipes/episode':>14} {'strokes/wipe':>13} "
          f"{'unsafe wipes':>13} {'mean score':>11}")
    for name in sorted({r["schedule"] for r in rows}):
        sub = [r for r in rows if r["schedule"] == name]
        print(f"{name:<12} {len(sub):>9} {np.mean([c for r in sub for c in r['cleaned']]):>14.2f} "
              f"{np.mean([r['wipes'] for r in sub]):>14.1f} {np.mean([k for r in sub for k in r['strokes']]):>13.1f} "
              f"{sum(r['unsafe_wipes'] for r in sub):>13} {np.mean([r['score'] for r in sub]):>11.2f}")
    first = np.array([r["removed_fraction"][0] for r in rows if r["removed_fraction"]])
    print(f"first wipe of the episode removed < 50 % in {np.mean(first < 0.5):.2f} of episodes; "
          f"score = spills cleaned - {LAMBDA_FORCE:g} * total force")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--out", default="data/patch_v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--physics", choices=["cached", "mujoco"], default="cached")
    parser.add_argument("--step", type=float, default=DEPTH_STEP, help="cache grid step (m); for testing only")
    args = parser.parse_args()
    out = Path(args.out)

    if not args.summary_only:
        out.mkdir(parents=True, exist_ok=True)
        todo = [i for i in range(args.episodes) if not (out / f"episode_{i:05d}.npz").exists()]
        print(f"Generating {len(todo)} of {args.episodes} episodes with {args.workers} workers into {out} "
              f"({args.physics} physics)")
        if args.physics == "cached":
            from env.patch_cache import ensure_patch_cache
            ensure_patch_cache(args.step, args.workers)
        t0, done = time.perf_counter(), 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(args.physics, args.step), mp_context=_SPAWN) as pool:
            futures = [pool.submit(generate_one, i, args.seed, str(out)) for i in todo]
            for fut in as_completed(futures):
                fut.result()
                done += 1
                if done % max(1, len(todo) // 10) == 0 or done == len(todo):
                    el = time.perf_counter() - t0
                    print(f"  {done}/{len(todo)} episodes, {el / 60:.1f} min elapsed, "
                          f"~{el / done * (len(todo) - done) / 60:.1f} min left")
    summarize(out)


if __name__ == "__main__":
    main()
