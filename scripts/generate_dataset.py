"""Generate a dataset of wiping episodes in parallel (one worker process per CPU core).

Each episode: tau ~ Uniform(TAU_RANGE), a random stain, K wipes whose depths follow one of the
data-collection schedules (env/dataset.py: increasing 50 %, random 30 %, near-oracle 20 %).
Episodes are written as data/<name>/episode_00000.npz ...; existing files are skipped, so an
interrupted run can be resumed by running the same command again. A summary (and manifest.json) is
written at the end.

Usage:
    python scripts/generate_dataset.py --episodes 200 --out data/v0          # default 14 workers
    python scripts/generate_dataset.py --summary-only --out data/v0          # just re-print the summary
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
from env.dataset import SCHEDULE_PROBS, load_episode, sample_depths, save_episode  # noqa: E402
from env.task import F_MAX, TAU_RANGE, oracle_depth  # noqa: E402

_ENV = None  # one environment per worker process


def _init_worker() -> None:
    global _ENV
    from env.wipe_env import WipeEnv
    _ENV = WipeEnv()


def episode_plan(index: int, base_seed: int, n_wipes: int) -> dict:
    """Everything random about an episode, drawn from its own seed (independent of worker order)."""
    rng = np.random.default_rng([base_seed, index])
    tau = float(rng.uniform(*TAU_RANGE))
    schedule = str(rng.choice(list(SCHEDULE_PROBS), p=list(SCHEDULE_PROBS.values())))
    depths = sample_depths(schedule, tau, n_wipes, rng)
    stain_seed = int(rng.integers(0, 2**31 - 1))
    return {"tau": tau, "schedule": schedule, "depths": depths.tolist(), "stain_seed": stain_seed}


def run_episode(index: int, base_seed: int, n_wipes: int, out_dir: str) -> tuple[int, float]:
    path = Path(out_dir) / f"episode_{index:05d}.npz"
    if path.exists():
        return index, 0.0
    t0 = time.perf_counter()
    plan = episode_plan(index, base_seed, n_wipes)
    images = [_ENV.reset(tau=plan["tau"], stain_seed=plan["stain_seed"])]
    infos = []
    for d in plan["depths"]:
        img, info = _ENV.step(d)
        images.append(img)
        infos.append(info)
    tmp = path.with_suffix(".tmp.npz")
    save_episode(tmp, images, infos, schedule=plan["schedule"], stain_seed=plan["stain_seed"])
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
        remaining = ep["amounts"][-1].astype(float).sum() / max(ep["amounts"][0].astype(float).sum(), 1e-9)
        rows.append({
            "file": f.name, "tau": float(ep["tau"]), "schedule": ep["schedule"],
            "depths_cm": [round(100 * float(d), 3) for d in ep["depths"]],
            "removed_fraction": [round(float(r), 4) for r in ep["removed_fraction"]],
            "final_remaining": round(float(remaining), 4),
            "unsafe_wipes": int((ep["max_avg_force"] > F_MAX).sum()),
        })
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(rows, fh, indent=1)

    taus = np.array([r["tau"] for r in rows])
    depths = np.concatenate([r["depths_cm"] for r in rows])
    size_mb = sum(f.stat().st_size for f in files) / 2**20
    print(f"\n{len(rows)} episodes, {len(depths)} wipes, {size_mb:.1f} MB in {out_dir}")
    print(f"tau: min {taus.min():.1f}, max {taus.max():.1f}, mean {taus.mean():.1f} N")
    print(f"depth: min {depths.min():.2f}, max {depths.max():.2f} cm; histogram (0.5 cm bins): "
          f"{np.histogram(depths, bins=np.arange(0, 3.01, 0.5))[0].tolist()}")
    print(f"{'schedule':<12} {'episodes':>9} {'cleaned (<5% left)':>19} {'mean final left':>16} {'unsafe wipes':>13}")
    for name in SCHEDULE_PROBS:
        sub = [r for r in rows if r["schedule"] == name]
        if not sub:
            continue
        left = np.array([r["final_remaining"] for r in sub])
        print(f"{name:<12} {len(sub):>9} {np.mean(left < 0.05):>19.2f} {left.mean():>16.3f} "
              f"{sum(r['unsafe_wipes'] for r in sub):>13}")
    # How informative is the first wipe? Fraction of episodes where wipe 1 removed less than half.
    first = np.array([r["removed_fraction"][0] for r in rows])
    print(f"first wipe removed < 50 % in {np.mean(first < 0.5):.2f} of episodes "
          f"(these 'failed first tries' are what the history has to learn from)")
    print(f"oracle depths for reference: tau = 4 N -> {100 * oracle_depth(4):.2f} cm, "
          f"16 N -> {100 * oracle_depth(16):.2f} cm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--wipes", type=int, default=4)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/v0")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.summary_only:
        todo = [i for i in range(args.episodes) if not (out / f"episode_{i:05d}.npz").exists()]
        print(f"Generating {len(todo)} of {args.episodes} episodes ({args.wipes} wipes each) "
              f"with {args.workers} workers into {out}")
        t0 = time.perf_counter()
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futures = [pool.submit(run_episode, i, args.seed, args.wipes, str(out)) for i in todo]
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
