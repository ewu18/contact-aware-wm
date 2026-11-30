"""Judge every closed-loop decision of the evaluation against the Bayes-optimal choice for the same history.

scripts/check_calibration.py does this on the logged validation data. A planner, however, visits its
own states: the histories it creates itself can be rare in the training data. This script replays
the evaluation episodes in runs/eval/results.json: for each decision it rebuilds the history from the
logged depths and the table's tau (removed fraction = the measured response curve, which matches the
MuJoCo removal within 0.002), computes the Bayes posterior as BayesDecider does, and reports the depth
difference and the regret in expected per-wipe J. Decisions are grouped by what the history says:

  no history                first wipe of a table
  after failure             a later wipe on the same stain
  new stain, failures seen  first wipe of stain 2 / 3, and some earlier wipe left > 10 % of its stain
  new stain, only successes first wipe of stain 2 / 3, and every earlier stain was cleaned by one wipe

Usage:
    python scripts/closed_loop_regret.py [--results runs/eval/results.json] [--settings D Ddec C I]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _objective  # noqa: E402

_objective.from_results()     # same objective as the evaluation, before env.task is imported
from check_calibration import COST, best, bayes_curve  # noqa: E402
from env.stain import StainConfig, removal_fraction  # noqa: E402
from env.task import CLEAN_THRESHOLD, nominal_force  # noqa: E402
from learning.world_model import DEPTH_GRID  # noqa: E402

GROUPS = ("no history", "after failure", "new stain, failures seen", "new stain, only successes")
NAMES = {"A": "A DP", "B": "B DP+h", "Amean": "A mean16", "Bmean": "B mean16", "C": "C WM", "D": "D WM+h",
         "Ddec": "D decode", "E": "E oracle", "F": "F oracle-J", "G": "G probe", "H": "H deep",
         "I": "I Bayes"}


def removed(depth: float, tau: float) -> float:
    return float(removal_fraction(nominal_force(depth), tau, StainConfig().width))


def grid_index(depth: float) -> int:
    return int(np.argmin(np.abs(DEPTH_GRID - depth)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/eval/results.json")
    ap.add_argument("--settings", nargs="*", default=["A", "B", "Amean", "Bmean", "C", "D", "Ddec", "G", "I"])
    args = ap.parse_args()
    results = json.loads(Path(args.results).read_text())
    episodes = [r for r in results if r["kind"] == "episode"]

    print(f"{'setting':<9} {'group':<26} {'n':>4} {'depth - d* (cm)':>16} {'share < d* - 0.1 cm':>20} "
          f"{'regret in J':>12} {'cleans stain':>13}")
    for s in args.settings:
        rows = {g: [] for g in GROUPS}
        for ep in (e for e in episodes if e["setting"] == s):
            tau, depths, stains = ep["tau"], ep["depths"], ep["stain_index"]
            amount, cleaned_in_one = 1.0, True
            for k, (d, st) in enumerate(zip(depths, stains)):
                if k == 0:
                    group = "no history"
                elif stains[k - 1] == st:
                    group = "after failure"
                else:
                    amount = 1.0
                    group = "new stain, only successes" if cleaned_in_one else "new stain, failures seen"
                r_hist = [removed(x, tau) for x in depths[:k]]
                curve = bayes_curve(depths[:k], r_hist)
                k_star, k_d = best(curve), grid_index(d)
                regret = (curve[k_star] - COST[k_star]) - (curve[k_d] - COST[k_d])
                amount *= 1.0 - removed(d, tau)
                finished = amount < CLEAN_THRESHOLD
                rows[group].append([d - DEPTH_GRID[k_star], regret, finished])
                last_on_stain = k + 1 == len(depths) or stains[k + 1] != st
                if last_on_stain and not (stains[:k + 1].count(st) == 1 and finished):
                    cleaned_in_one = False
        if not any(rows.values()):
            continue
        for g in GROUPS:
            if not rows[g]:
                continue
            a = np.array(rows[g], dtype=float)
            print(f"{NAMES.get(s, s):<9} {g:<26} {len(a):>4} {100 * a[:, 0].mean():>+16.2f} "
                  f"{np.mean(a[:, 0] < -0.001):>20.2f} {a[:, 1].mean():>12.3f} {a[:, 2].mean():>13.2f}")
        print()


if __name__ == "__main__":
    main()
