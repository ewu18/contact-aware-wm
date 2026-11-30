"""Compare two evaluations of the same tables under different objectives (difference in differences).

For a pair of settings (X, Y) and two result files (a: the original objective, b: the changed one), the
per-table quantity (X - Y under b) - (X - Y under a) measures how much X gains on Y when the objective
changes. Both evaluations play the same test tables, so the difference is paired table by table.
Each file is scored with its own objective (stored in the results).

Usage:
    python scripts/compare_objectives.py --a runs/eval/results.json --b runs/eval_fmax16/results.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = [("D", "B"), ("D", "Bmean"), ("Ddec", "B"), ("Ddec", "Bmean"), ("I", "Bmean"), ("F", "E"),
         ("D", "I"), ("Ddec", "I"), ("Bmean", "I")]
NAMES = {"A": "A DP", "B": "B DP+h", "Amean": "A mean16", "Bmean": "B mean16", "C": "C WM", "D": "D WM+h",
         "Ddec": "D decode", "E": "E oracle", "F": "F oracle-J", "G": "G probe", "H": "H deep",
         "I": "I Bayes"}


def scores(path: str) -> dict:
    res = [r for r in json.loads(Path(path).read_text()) if r["kind"] == "episode"]
    out = {}
    for r in res:
        out.setdefault(r["setting"], {})[round(r["tau"], 9)] = r["score"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="runs/eval/results.json", help="original objective")
    ap.add_argument("--b", default="runs/eval_fmax16/results.json", help="changed objective")
    args = ap.parse_args()
    a, b = scores(args.a), scores(args.b)
    print(f"{'pair':<22} {'diff under a':>13} {'diff under b':>13} {'change (b - a)':>20}")
    for x, y in PAIRS:
        if not all(s in a and s in b for s in (x, y)):
            continue
        keys = sorted(set(a[x]) & set(a[y]) & set(b[x]) & set(b[y]))
        da = np.array([a[x][k] - a[y][k] for k in keys])
        db = np.array([b[x][k] - b[y][k] for k in keys])
        dd = db - da
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        print(f"{NAMES[x] + ' - ' + NAMES[y]:<22} {da.mean():>+13.3f} {db.mean():>+13.3f} "
              f"{dd.mean():>+10.3f} +- {se:.3f} (z = {dd.mean() / se:+.1f}, {len(dd)} tables)")
    print("\nSetting scores (a -> b):")
    for s in sorted(set(a) & set(b), key=list(NAMES).index):
        print(f"  {NAMES[s]:<11} {np.mean(list(a[s].values())):>+7.3f} -> {np.mean(list(b[s].values())):>+7.3f}")


if __name__ == "__main__":
    main()
