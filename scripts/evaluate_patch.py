"""Closed-loop evaluation of the spatial task on the test tables, with the references alongside.

Plays the same test tables (hidden tau map + three spills; env/patch_task.test_tables) with the world
models and with the references of env/patch_task.py, using cached physics. The learned deciders see
the images through the noisy camera (each image noised once, when captured) and their own past
actions. One process: with cached physics the time goes into the models, which run on the GPU.

Settings: A, B (Diffusion Policy without / with the spatial memory; Amed, Bmed use the per-patch median
of 8 samples), C, D (world model + planner, without / with the spatial memory), Ds (the ablation whose
memory holds only the depths and one removed fraction per wipe) and the references
oracle_J, oracle_d95, probe_memory, probe, stained_deep, blind_deep.

Usage:
    python scripts/evaluate_patch.py                               # 200 tables, runs/patch_wm_*, runs/patch_encoder
    python scripts/evaluate_patch.py --settings C D --tables 50
    python scripts/evaluate_patch.py --f-max 16 --out runs/patch_eval_fmax16
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _objective  # noqa: E402

_objective.from_argv()        # --f-max / --lambda-force, before env.task is imported anywhere

import torch  # noqa: E402

from env import patch_task as T  # noqa: E402
from env.camera_noise import NoisyCameraEnv  # noqa: E402
from env.patch_cache import CachedPatchWipeEnv, ensure_patch_cache  # noqa: E402
from env.physics_cache import DEPTH_STEP  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, N_STAINS  # noqa: E402

WORLD_MODELS = ["C", "D", "Ds", "P"]
POLICIES = {"A": ("A", "sample"), "B": ("B", "sample"), "Amed": ("A", "median"), "Bmed": ("B", "median")}
LEARNED = ["A", "B", "Amed", "Bmed"] + WORLD_MODELS
REFERENCES = ["oracle_J", "oracle_d95", "probe_memory", "probe", "stained_deep", "blind_deep"]
NAMES = {"A": "A  DP", "B": "B  DP + memory", "Amed": "A  DP, median of 8", "Bmed": "B  DP + mem., median",
         "C": "C  WM", "D": "D  WM + memory", "Ds": "Ds WM + scalar mem.", "P": "P  pixel WM + memory", "oracle_J": "oracle (max J)", "oracle_d95": "oracle (95 %)",
         "probe_memory": "probe + memory", "probe": "probe and deepen", "stained_deep": "deep, stained only",
         "blind_deep": "deep, everywhere"}
PAIRS = [("B", "A", "memory, with a direct policy"), ("D", "C", "memory, with a world model"),
         ("P", "D", "pixel vs. latent dynamics, both with spatial memory"),
         ("D", "B", "world model vs. direct policy, both with memory"),
         ("D", "Bmed", "world model vs. direct policy (median of 8), both with memory"),
         ("C", "A", "world model vs. direct policy, both without memory"),
         ("B", "stained_deep", "B vs. no inference at all"),
         ("D", "Ds", "spatial memory vs. scalar outcomes"),
         ("Ds", "C", "scalar-outcome memory vs. none"), ("D", "stained_deep", "D vs. no inference at all"),
         ("D", "probe_memory", "D vs. per-patch probing with memory"), ("oracle_J", "D", "what knowing tau would still add"),
         ("C", "stained_deep", "C vs. no inference at all")]


def reference(setting: str, env):
    return {"oracle_J": lambda: T.PatchOracle(env, "J"), "oracle_d95": lambda: T.PatchOracle(env, "d95"),
            "probe_memory": lambda: T.ProbeDeepen(env, memory=True), "probe": lambda: T.ProbeDeepen(env),
            "stained_deep": lambda: T.FixedDepth(env), "blind_deep": lambda: T.FixedDepth(env, stained_only=False)}[setting]()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=int, default=200)
    ap.add_argument("--settings", nargs="+", default=None, choices=LEARNED + REFERENCES,
                    help="default: the learned models found in --wm-dir, then all references")
    ap.add_argument("--wm-dir", default="runs")
    ap.add_argument("--encoder", default="runs/patch_encoder/encoder.pt")
    ap.add_argument("--out", default="runs/patch_eval")
    ap.add_argument("--max-wipes", type=int, default=T.MAX_WIPES_PER_SPILL)
    ap.add_argument("--no-camera-noise", action="store_true")
    ap.add_argument("--f-max", type=float, default=None, help="test-time safety limit (N); default 22")
    ap.add_argument("--lambda-force", type=float, default=None, help="test-time force price (per N); default 0.05")
    ap.add_argument("--step", type=float, default=DEPTH_STEP, help="cache grid step (m); for testing only")
    args = ap.parse_args()

    def model_file(setting: str) -> Path:
        if setting in POLICIES:
            return Path(args.wm_dir) / f"patch_policy_{POLICIES[setting][0]}" / "policy.pt"
        if setting == "P":
            return Path(args.wm_dir) / "patch_pixel_wm_P" / "wm.pt"
        return Path(args.wm_dir) / f"patch_wm_{setting}" / "wm.pt"

    if args.settings is None:
        args.settings = [s for s in LEARNED if model_file(s).exists()] + REFERENCES
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "objective.json").write_text(json.dumps({"f_max": F_MAX, "lambda_force": LAMBDA_FORCE, "physics": "cached"}))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_patch_cache(args.step)
    env = CachedPatchWipeEnv(step=args.step)
    tables = T.test_tables(args.tables)
    print(f"Objective: F_max = {F_MAX:g} N, lambda = {LAMBDA_FORCE:g} per N; up to {args.max_wipes} wipes per spill; "
          f"{args.tables} tables; device: {device}")

    results = []
    for setting in args.settings:
        t0 = time.perf_counter()
        learned = None
        if setting in POLICIES:
            from learning.patch_deciders import PatchPolicyDecider
            learned = PatchPolicyDecider(str(model_file(setting)), args.encoder, mode=POLICIES[setting][1], device=device)
        elif setting == "P":
            from learning.patch_deciders import PatchPixelWorldModelDecider
            learned = PatchPixelWorldModelDecider(str(model_file(setting)), args.encoder, device)
        elif setting in WORLD_MODELS:
            from learning.patch_deciders import PatchWorldModelDecider
            learned = PatchWorldModelDecider(str(model_file(setting)), args.encoder, device)
        for tau_seed, stain_seeds in tables:
            if learned is not None:
                torch.manual_seed(tau_seed)
                play_env = env if args.no_camera_noise else NoisyCameraEnv(env, np.random.default_rng([T.TEST_SEED, tau_seed]))
                decide = learned
            else:
                play_env, decide = env, reference(setting, env)
            ep = T.run_patch_episode(play_env, tau_seed, stain_seeds, decide, max_wipes=args.max_wipes)
            rec = ep["records"]
            results.append({"setting": setting, "tau_seed": tau_seed, "score": T.patch_episode_score(ep),
                            "cleaned": [float(c) for c in ep["cleaned"]],
                            "wipes": [sum(r["stain_index"] == k for r in rec) for k in range(N_STAINS)],
                            "strokes": [int(r["n_strokes"]) for r in rec],
                            "actions": [[round(float(d), 5) for d in r["action"]] for r in rec],
                            "force": float(sum(r["mean_force"] for r in rec)),
                            "unsafe": int(sum(r["max_avg_force"] > F_MAX for r in rec))})
        print(f"  {NAMES[setting]:<20} {args.tables} episodes in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    (out / "results.json").write_text(json.dumps(results))

    print(f"\nEpisodes ({args.tables} tables, {N_STAINS} spills each); score = spills cleaned - {LAMBDA_FORCE:g} * total force (max {N_STAINS})")
    print(f"{'setting':<20} {'score':>7} {'+-':>5} {'cleaned/spill':>14} {'wipes/spill':>12} {'strokes/wipe':>13} "
          f"{'total force':>12} {'unsafe':>7}   wipes used per spill (share of spills): 0 1 2 3 4 ...")
    for s in args.settings:
        sub = [r for r in results if r["setting"] == s]
        score = np.array([r["score"] for r in sub])
        wipes = np.concatenate([r["wipes"] for r in sub])
        strokes = np.concatenate([r["strokes"] for r in sub]) if any(r["strokes"] for r in sub) else np.zeros(1)
        hist = " ".join(f"{np.mean(wipes == k):.2f}" for k in range(0, args.max_wipes + 1))
        print(f"{NAMES[s]:<20} {score.mean():>+7.3f} {score.std(ddof=1) / np.sqrt(len(score)):>5.2f} "
              f"{np.mean([c for r in sub for c in r['cleaned']]):>14.3f} {wipes.mean():>12.2f} {strokes.mean():>13.1f} "
              f"{np.mean([r['force'] for r in sub]):>10.1f} N {np.mean([r['unsafe'] for r in sub]):>7.3f}   {hist}")
    print("(+- = standard error of the mean score; force of a wipe = sum of stroke forces / number of patches)")

    by = {s: {r["tau_seed"]: r for r in results if r["setting"] == s} for s in args.settings}
    print("\nPaired differences (same tables):")
    for a, b, what in PAIRS:
        if a in by and b in by:
            d = np.array([by[a][k]["score"] - by[b][k]["score"] for k in by[a]])
            se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"  {NAMES[a]:<18} - {NAMES[b]:<20} {d.mean():>+7.3f} +- {se:.3f}  (z {d.mean() / max(se, 1e-9):+.1f})   {what}")
    shown = [s for s in args.settings if s in LEARNED]
    if shown:
        print("\nBy spill (cleaned share of the spill / wipes used on it):")
        print(f"  {'':<22}" + "".join(f"{'spill ' + str(k + 1):>16}" for k in range(N_STAINS)))
        for s in shown:
            print(f"  {NAMES[s]:<22}" + "".join(
                f"{np.mean([r['cleaned'][k] for r in by[s].values()]):>10.3f} /{np.mean([r['wipes'][k] for r in by[s].values()]):>4.2f}"
                for k in range(N_STAINS)))
    print(f"\nSaved {out / 'results.json'}")


if __name__ == "__main__":
    main()
