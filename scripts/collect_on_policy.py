"""Collect episodes with world model D itself choosing the depths (data aggregation).

The closed-loop check (scripts/closed_loop_regret.py) showed that D's planner visits states that are rare
in the logged data, above all histories with near-miss wipes (a partial removal just short of the 10 %
threshold), and that it is most wrong exactly there. The standard remedy for this distribution shift is
to collect data in the states the planner visits and train on them too (data aggregation, as in DAgger).

Each decision is D's planned depth; with probability --explore-prob it is perturbed by Gaussian noise of
--explore-std, so the data also show what happens on both sides of D's choice. D sees the images through
the camera noise model, as in evaluation; the episodes are saved noise-free, like the main dataset
(noise is added again during training). The depths depend only on what the robot observes, never on tau,
so this data is not confounded (unlike the near_oracle schedule). Schedule name: "on_policy".

Usage:
    python scripts/collect_on_policy.py --episodes 600 --out data/onpolicy1
Train with it:
    python scripts/train_world_model.py --data data/v1 --extra-data data/onpolicy1
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.camera_noise import add_camera_noise  # noqa: E402
from env.dataset import run_episode, save_episode  # noqa: E402
from env.task import DEPTH_RANGE, N_STAINS, TAU_RANGE, predicted_unsafe  # noqa: E402

MIN_DEPTH = 0.0005
_W = {}


class NoisyView:
    """Shows a decider the episode through the camera noise model; each image is noised once."""

    def __init__(self, decide, rng):
        self.decide, self.rng, self.seen = decide, rng, {}

    def _noisy(self, image):
        key = id(image)
        if key not in self.seen:
            self.seen[key] = (image, add_camera_noise(image, self.rng))   # keep image alive: ids stay unique
        return self.seen[key][1]

    def __call__(self, ctx):
        hist = [dict(r, image_before=self._noisy(r["image_before"]), image_after=self._noisy(r["image_after"]))
                for r in ctx["history"]]
        return self.decide(dict(ctx, image=self._noisy(ctx["image"]), history=hist))


def _init_worker(args: dict) -> None:
    import torch
    torch.set_num_threads(1)
    from env.physics_cache import make_env
    from learning.deciders import WorldModelDecider
    _W["env"] = make_env(args["physics"])
    _W["D"] = WorldModelDecider(args["wm"], args["encoder"])
    _W["args"] = args


def max_safe_depth() -> float:
    grid = np.arange(MIN_DEPTH, DEPTH_RANGE[1] + 1e-9, 0.0005)
    return float(grid[~predicted_unsafe(grid)].max())


def collect_one(index: int) -> tuple[int, float]:
    a = _W["args"]
    path = Path(a["out"]) / f"episode_{index:05d}.npz"
    if path.exists():
        return index, 0.0
    t0 = time.perf_counter()
    rng = np.random.default_rng([a["seed"], index])
    tau = float(rng.uniform(*TAU_RANGE))
    stain_seeds = [int(x) for x in rng.integers(0, 2**31 - 1, N_STAINS)]
    view = NoisyView(_W["D"], np.random.default_rng([a["seed"], index, 1]))
    d_max = max_safe_depth()

    def choose(ctx):
        d = float(view(ctx))
        if rng.random() < a["explore_prob"]:
            d += a["explore_std"] * rng.standard_normal()
        return float(np.clip(d, MIN_DEPTH, d_max))

    episode = run_episode(_W["env"], tau, stain_seeds, choose)
    tmp = path.with_suffix(".tmp.npz")
    save_episode(tmp, episode, schedule="on_policy")
    os.replace(tmp, path)
    return index, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--out", default="data/onpolicy1")
    ap.add_argument("--wm", default="runs/wm_D/wm.pt")
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--explore-prob", type=float, default=0.5)
    ap.add_argument("--explore-std", type=float, default=0.003, help="m (0.3 cm)")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--physics", choices=["mujoco", "cached"], default="cached",
                    help="mujoco: simulate every wipe; cached: precomputed physics (env/physics_cache.py)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(args.episodes) if not (out / f"episode_{i:05d}.npz").exists()]
    print(f"Collecting {len(todo)} of {args.episodes} episodes with {args.wm} (explore p={args.explore_prob}, "
          f"std {100 * args.explore_std:.1f} cm) on {args.workers} workers into {out}")
    t0, done = time.perf_counter(), 0
    if args.physics == "cached":  # build once here, not in every worker
        from env.physics_cache import ensure_physics_cache
        print(f"Physics: cached ({ensure_physics_cache(workers=args.workers)})")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=({**vars(args), "out": str(out)},)) as pool:
        for fut in as_completed([pool.submit(collect_one, i) for i in todo]):
            fut.result()
            done += 1
            if done % max(1, len(todo) // 20) == 0 or done == len(todo):
                el = time.perf_counter() - t0
                print(f"  {done}/{len(todo)} episodes, {el / 60:.1f} min elapsed, "
                      f"~{el / done * (len(todo) - done) / 60:.1f} min left", flush=True)
    from generate_dataset import summarize
    summarize(out)


if __name__ == "__main__":
    main()
