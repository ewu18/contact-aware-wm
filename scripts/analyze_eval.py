"""Break down closed-loop results (runs/eval/results.json) to see where each setting gains or loses.

For each setting: score split into "cleaned" and "force cost", the depth of the very first wipe on a new
table, and, per stain (1st, 2nd, 3rd), how many wipes it took, how often the first wipe on that stain was
already enough, and the cleaned fraction.

Usage:
    python scripts/analyze_eval.py                       # reads runs/eval/results.json
    python scripts/analyze_eval.py --results path/to/results.json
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
from env.task import CLEAN_THRESHOLD, LAMBDA_FORCE, oracle_depth  # noqa: E402

NAMES = {"A": "A DP", "B": "B DP+h", "Amean": "A mean16", "Bmean": "B mean16", "C": "C WM", "D": "D WM+h",
         "Ddec": "D decode", "E": "E oracle", "F": "F oracle-J", "G": "G probe", "H": "H deep",
         "I": "I Bayes"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/eval/results.json")
    args = ap.parse_args()
    results = [r for r in json.load(open(args.results)) if r["kind"] == "episode"]
    settings = [s for s in NAMES if any(r["setting"] == s for r in results)]

    print(f"{'setting':<9} {'score':>7} {'cleaned (sum)':>14} {'force cost':>11} {'1st wipe depth':>15} "
          f"{'oracle 1st':>11}")
    for s in settings:
        sub = [r for r in results if r["setting"] == s]
        cleaned = np.mean([sum(r["cleaned"]) for r in sub])
        cost = np.mean([LAMBDA_FORCE * r["total_force"] for r in sub])
        first = np.array([r["depths"][0] for r in sub])
        orc = np.array([oracle_depth(r["tau"]) for r in sub])
        print(f"{NAMES[s]:<9} {np.mean([r['score'] for r in sub]):>7.3f} {cleaned:>14.3f} {cost:>11.3f} "
              f"{100 * first.mean():>9.2f} cm   {100 * orc.mean():>6.2f} cm")

    # Paired differences: every setting plays the same tables, so compare table by table.
    by = {s: {round(r["tau"], 9): r["score"] for r in results if r["setting"] == s} for s in settings}
    pairs = [("D", "C"), ("Ddec", "C"), ("D", "G"), ("Ddec", "G"), ("D", "I"), ("Ddec", "I"), ("Ddec", "D"),
             ("B", "A"), ("Bmean", "Amean"), ("B", "C"), ("Bmean", "C"), ("D", "B"), ("D", "Bmean"),
             ("Ddec", "Bmean"), ("Bmean", "I"), ("Bmean", "B"), ("F", "E"), ("D", "F"), ("Bmean", "F")]
    shown = [(a, b) for a, b in pairs if a in by and b in by]
    if shown:
        print("\nPaired score differences (same tables): mean, standard error, and share of tables where the first "
              "is better")
        for a, b in shown:
            keys = sorted(set(by[a]) & set(by[b]))
            diff = np.array([by[a][k] - by[b][k] for k in keys])
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            print(f"  {NAMES[a]:<9} - {NAMES[b]:<9} {diff.mean():>+7.3f} +- {se:.3f}  (z = {diff.mean() / se:>+5.1f}; "
                  f"better on {np.mean(diff > 1e-9):.2f}, worse on {np.mean(diff < -1e-9):.2f} of {len(diff)} tables)")

    print(f"\nPer stain: wipes used / share of stains cleaned (< {100 * CLEAN_THRESHOLD:.0f} % left) by the first "
          f"wipe / cleaned fraction")
    print(f"{'setting':<9} " + " ".join(f"{f'stain {k + 1}':>26}" for k in range(3)))
    for s in settings:
        sub = [r for r in results if r["setting"] == s]
        cols = []
        for k in range(3):
            n_wipes = np.array([sum(1 for i in r["stain_index"] if i == k) for r in sub])
            cleaned = np.array([r["cleaned"][k] for r in sub])
            cols.append(f"{n_wipes.mean():>5.2f} / {np.mean((n_wipes == 1) & (cleaned >= 1 - CLEAN_THRESHOLD)):>5.2f} "
                        f"/ {cleaned.mean():>5.3f}")
        print(f"{NAMES[s]:<9} " + " ".join(f"{c:>26}" for c in cols))

    print("\nFirst-wipe depth on a new table by tau (cm): the decision made with no information at all")
    bins = [(4, 7), (7, 10), (10, 13), (13, 16)]
    print(f"{'setting':<9} " + " ".join(f"{f'tau {a}-{b}':>10}" for a, b in bins) + "   score by the same tau bins")
    for s in settings:
        sub = [r for r in results if r["setting"] == s]
        t = np.array([r["tau"] for r in sub])
        d = np.array([r["depths"][0] for r in sub])
        sc = np.array([r["score"] for r in sub])
        cells = [f"{100 * d[(t >= a) & (t < b)].mean():>10.2f}" if ((t >= a) & (t < b)).any() else f"{'-':>10}"
                 for a, b in bins]
        scores = [f"{sc[(t >= a) & (t < b)].mean():>6.2f}" if ((t >= a) & (t < b)).any() else f"{'-':>6}"
                  for a, b in bins]
        print(f"{NAMES[s]:<9} " + " ".join(cells) + "   " + " ".join(scores))


if __name__ == "__main__":
    main()
