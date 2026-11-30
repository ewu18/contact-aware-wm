"""Reference deciders on the spatial task (no learning): what is there to gain, and from what?

Plays the same test tables (hidden tau map + three spills) with each reference of env/patch_task.py
and prints the episode score, how clean the spills get, wipes per spill, strokes per wipe, force and
unsafe wipes. The gaps between the rows say what each kind of information is worth:

    blind deep    -> stained deep     seeing where the stain is (skip clean patches)
    stained deep  -> probe            adapting the depth to the outcome, patch by patch
    probe         -> probe + memory   remembering the table from one spill to the next
    probe + memory-> oracles          knowing tau (and generalizing over a region instead of per patch)

Usage:
    python scripts/patch_references.py                       # 200 tables, cached physics
    python scripts/patch_references.py --max-wipes 3 --tables 100
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _objective  # noqa: E402

_objective.from_argv()        # --f-max / --lambda-force, before env.task is imported anywhere

from env.physics_cache import _SPAWN, DEPTH_STEP  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, N_STAINS  # noqa: E402

TEST_SEED = 20261130
SETTINGS = ["oracle_J", "oracle_d95", "probe_memory", "probe", "stained_deep", "blind_deep"]
NAMES = {"oracle_J": "oracle (max J)", "oracle_d95": "oracle (95 %)", "probe_memory": "probe + memory",
         "probe": "probe and deepen", "stained_deep": "deep, stained only", "blind_deep": "deep, everywhere"}
_W = {}


def _init(step: float, max_wipes: int) -> None:
    from env.patch_cache import CachedPatchWipeEnv
    _W["env"] = CachedPatchWipeEnv(step=step)
    _W["max_wipes"] = max_wipes


def _decider(setting: str, env):
    from env import patch_task as T
    return {"oracle_J": lambda: T.PatchOracle(env, "J"), "oracle_d95": lambda: T.PatchOracle(env, "d95"),
            "probe_memory": lambda: T.ProbeDeepen(env, memory=True), "probe": lambda: T.ProbeDeepen(env),
            "stained_deep": lambda: T.FixedDepth(env), "blind_deep": lambda: T.FixedDepth(env, stained_only=False)}[setting]()


def run_job(job: tuple) -> dict:
    from env.patch_task import patch_episode_score, run_patch_episode
    setting, tau_seed, stain_seeds = job
    env = _W["env"]
    ep = run_patch_episode(env, tau_seed, stain_seeds, _decider(setting, env), max_wipes=_W["max_wipes"])
    rec = ep["records"]
    wipes = [sum(r["stain_index"] == k for r in rec) for k in range(len(stain_seeds))]
    return {"setting": setting, "tau_seed": tau_seed, "score": patch_episode_score(ep),
            "cleaned": [float(c) for c in ep["cleaned"]], "wipes": wipes,
            "strokes": [r["n_strokes"] for r in rec], "force": float(sum(r["mean_force"] for r in rec)),
            "unsafe": int(sum(r["max_avg_force"] > F_MAX for r in rec))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=int, default=200)
    ap.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    ap.add_argument("--max-wipes", type=int, default=None, help="wipes allowed per spill (default: env/patch_task.py)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--step", type=float, default=DEPTH_STEP, help="cache grid step (m); for testing only")
    ap.add_argument("--f-max", type=float, default=None, help="safety limit (N); default 22")
    ap.add_argument("--lambda-force", type=float, default=None, help="force price (per N); default 0.05")
    args = ap.parse_args()

    from env.patch_cache import ensure_patch_cache
    from env.patch_task import MAX_WIPES_PER_SPILL
    max_wipes = args.max_wipes or MAX_WIPES_PER_SPILL
    ensure_patch_cache(args.step, args.workers)
    print(f"Objective: F_max = {F_MAX:g} N, lambda = {LAMBDA_FORCE:g} per N; up to {max_wipes} wipes per spill")

    rng = np.random.default_rng(TEST_SEED)
    tables = [(int(rng.integers(2**31 - 1)), [int(x) for x in rng.integers(0, 2**31 - 1, N_STAINS)])
              for _ in range(args.tables)]
    jobs = [(s, tau_seed, seeds) for s in args.settings for tau_seed, seeds in tables]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.step, max_wipes),
                             mp_context=_SPAWN) as pool:
        results = list(pool.map(run_job, jobs, chunksize=4))
    print(f"{len(jobs)} episodes in {(time.perf_counter() - t0) / 60:.1f} min on {args.workers} workers\n")

    print(f"Episodes ({args.tables} tables, {N_STAINS} spills each); score = spills cleaned - {LAMBDA_FORCE:g} * total force (max {N_STAINS})")
    print(f"{'reference':<20} {'score':>7} {'+-':>5} {'cleaned/spill':>14} {'wipes/spill':>12} {'strokes/wipe':>13} "
          f"{'total force':>12} {'unsafe':>7}   wipes used per spill (share of spills): 1 2 3 4 ...")
    for s in args.settings:
        sub = [r for r in results if r["setting"] == s]
        score = np.array([r["score"] for r in sub])
        wipes = np.concatenate([r["wipes"] for r in sub])
        strokes = np.concatenate([r["strokes"] for r in sub]) if any(r["strokes"] for r in sub) else np.zeros(1)
        hist = " ".join(f"{np.mean(wipes == k):.2f}" for k in range(1, max_wipes + 1))
        print(f"{NAMES[s]:<20} {score.mean():>+7.3f} {score.std(ddof=1) / np.sqrt(len(score)):>5.2f} "
              f"{np.mean([c for r in sub for c in r['cleaned']]):>14.3f} {wipes.mean():>12.2f} {strokes.mean():>13.1f} "
              f"{np.mean([r['force'] for r in sub]):>10.1f} N {np.mean([r['unsafe'] for r in sub]):>7.3f}   {hist}")
    print("(+- = standard error of the mean score; force of a wipe = sum of stroke forces / number of patches)")

    by = {s: {r["tau_seed"]: r["score"] for r in results if r["setting"] == s} for s in args.settings}
    pairs = [("stained_deep", "blind_deep", "seeing where the stain is"),
             ("probe", "stained_deep", "adapting depth to the outcome"),
             ("probe_memory", "probe", "memory across spills"),
             ("oracle_J", "probe_memory", "knowing tau")]
    print("\nPaired differences (same tables):")
    for a, b, what in pairs:
        if a in by and b in by:
            d = np.array([by[a][k] - by[b][k] for k in by[a]])
            print(f"  {NAMES[a]:<20} - {NAMES[b]:<20} {d.mean():>+7.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}   ({what})")


if __name__ == "__main__":
    main()
