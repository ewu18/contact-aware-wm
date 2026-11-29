"""DEVELOPMENT ONLY: episodes in the same format as generate_dataset.py, without running the physics.

Removal is computed from the measured wipe response (env/task.py: nominal_force, and the removal rule
r = sigmoid((F - tau) / w)), applied uniformly to the stain, which is what the full simulation produces
(the pass-averaged force is uniform over the stain; scripts/check_wipe.py). Images are rendered with the
real camera model and stain painter. This makes thousands of episodes in a minute, for testing model code
at realistic data sizes on a machine without many cores. Real experiments use generate_dataset.py.

Usage:
    python scripts/generate_fast_dataset.py --episodes 1000 --out data/fast
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.dataset import episode_seeds, save_episode  # noqa: E402
from env.stain import StainConfig, removal_fraction  # noqa: E402
from env.task import CLEAN_THRESHOLD, MAX_WIPES_PER_STAIN, PEAK_MARGIN, nominal_force  # noqa: E402
from env.wipe_env import WipeEnv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--out", default="data/fast")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = WipeEnv()           # only for the stain field, the camera and the renderer
    w = StainConfig().width
    for i in range(args.episodes):
        plan = episode_seeds(i, args.seed)
        depths = iter(plan["depths"])
        records, cleaned = [], []
        for k, seed in enumerate(plan["stain_seeds"]):
            image = env.reset(plan["tau"], stain_seed=seed) if k == 0 else env.new_stain(stain_seed=seed)
            initial = env.field.amount.sum()
            for _ in range(MAX_WIPES_PER_STAIN):
                if env.field.amount.sum() < CLEAN_THRESHOLD * initial:
                    break
                d = float(next(depths))
                f = float(nominal_force(d))
                r = float(removal_fraction(f, plan["tau"], w))
                before = env.field.amount.copy()
                env.field.set_amount(before * (1 - r))
                image_after = env.render()
                records.append({"image_before": image, "image_after": image_after, "depth": d, "stain_index": k,
                                "removed_fraction": r, "amount_before": before, "amount_after": env.field.amount.copy(),
                                "mean_force": f, "max_avg_force": f + PEAK_MARGIN})
                image = image_after
            cleaned.append(1.0 - env.field.amount.sum() / initial)
        save_episode(out / f"episode_{i:05d}.npz",
                     {"records": records, "cleaned": cleaned, "tau": plan["tau"], "stain_seeds": plan["stain_seeds"]},
                     schedule=plan["schedule"])
        if (i + 1) % max(1, args.episodes // 10) == 0:
            print(f"  {i + 1}/{args.episodes}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
