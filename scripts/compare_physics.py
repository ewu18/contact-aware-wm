"""Compare two evaluations of the same tables that differ only in the physics (MuJoCo vs. cache).

Pairs the episodes by (setting, table) and reports, per setting: the mean score under each, the
paired difference with its standard error, the largest per-table difference, how many episodes made
the same number of wipes, and the largest depth difference among those (methods that choose depths on
the planners' grid repeat them exactly; continuous-depth policies differ slightly as soon as one
interpolated wipe changes the images they see). Key experiment 1: second depth d2 per setting.

Usage:
    python scripts/compare_physics.py --a runs/eval/results.json --b runs/eval_cached/results.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path: str) -> tuple[dict, dict]:
    episodes, ke1 = {}, {}
    for r in json.loads(Path(path).read_text()):
        if r["kind"] == "episode":
            episodes[(r["setting"], round(r["tau"], 9))] = r
        else:
            ke1.setdefault((r["setting"], round(r["tau"], 9)), []).append(r["d2"])
    return episodes, ke1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="runs/eval/results.json", help="MuJoCo physics")
    ap.add_argument("--b", default="runs/eval_cached/results.json", help="cached physics")
    args = ap.parse_args()
    ea, ka = load(args.a)
    eb, kb = load(args.b)

    settings = sorted({s for s, _ in ea} & {s for s, _ in eb})
    only = sorted({s for s, _ in ea} ^ {s for s, _ in eb})
    print(f"a = {args.a}\nb = {args.b}")
    if only:
        print(f"(settings in only one file, skipped: {', '.join(only)})")
    print(f"\n{'setting':<8} {'tables':>6} {'score a':>9} {'score b':>9} {'b - a':>9} {'SE':>8} "
          f"{'max |b - a|':>12} {'same # wipes':>13} {'max |d_b - d_a|':>16}")
    for s in settings:
        keys = sorted(k for k in ea if k[0] == s and k in eb)
        if not keys:
            continue
        sa = np.array([ea[k]["score"] for k in keys])
        sb = np.array([eb[k]["score"] for k in keys])
        d = sb - sa
        same = [k for k in keys if len(ea[k]["depths"]) == len(eb[k]["depths"])]
        dd = max((float(np.max(np.abs(np.array(ea[k]["depths"]) - np.array(eb[k]["depths"])))) for k in same
                  if ea[k]["depths"]), default=0.0)
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        print(f"{s:<8} {len(keys):>6} {sa.mean():>+9.3f} {sb.mean():>+9.3f} {d.mean():>+9.4f} {se:>8.4f} "
              f"{np.abs(d).max():>12.2e} {len(same):>9}/{len(keys)} {100 * dd:>13.2e} cm")

    common = sorted(k for k in ka if k in kb and len(ka[k]) == len(kb[k]))
    if common:
        print("\nKey experiment 1, second depth d2: |b - a| over tau_B and stains (cm)")
        for s in sorted({k[0] for k in common}):
            diffs = np.abs(np.concatenate([100 * (np.array(kb[k]) - np.array(ka[k])) for k in common if k[0] == s]))
            print(f"  {s:<8} n = {len(diffs):>3}   mean {diffs.mean():.4f}   max {diffs.max():.4f}")


if __name__ == "__main__":
    main()
