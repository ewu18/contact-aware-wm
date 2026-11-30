"""Closed-loop evaluation in the MuJoCo environment.

Every setting plays the same test tables (hidden tau, three stains each) making its own decisions, and
the key experiments are run in the simulator:

  episodes   episode_score, cleaned fraction per stain, wipes, total force, unsafe wipes.
  key exp 1  on tables with tau_B = 10..16 N and one fixed stain, the first wipe is forced to d1 = 1 cm
             (it removes almost nothing, so the image is unchanged); record the setting's second depth d2.
  key exp 2  from the episodes: the depth each setting uses for its first wipe on the second stain.

Settings (see learning/deciders.py):
  C, D   world model + planner, without / with history (runs/wm_C/wm.pt, runs/wm_D/wm.pt)
  Ddec   D with the old planner that reads r from the decoded predicted latent
  A, B   Diffusion Policy without / with history, one sample per decision (runs/policy_A, runs/policy_B)
  Amean, Bmean   the same policies, mean of 16 samples per decision
  E      oracle demonstrator (knows tau; 95 % depth, the policies' label), clipped to the safety limit
  F      greedy oracle (knows tau; maximizes J under the current objective)
  G      probe-and-deepen rule       H  deepest safe wipe
  I      Bayes-greedy (true response model, posterior over tau, maximizes expected J)
The shared stopping rule (stain below 10 %) is applied by the environment for every setting.
Images are observed through the camera noise model (env/camera_noise.py) unless --no-camera-noise; the
noise of each job is seeded from its table, so a rerun gives the same numbers.

Test-time objective change (no retraining): --f-max N sets the safety limit, --lambda-force L the force
price, for the planners, the references, the safety clipping and the score; saved to objective.json
next to the results so that the analysis scripts use the same values.

Usage:
    python scripts/evaluate.py --tables 100                     # all settings, workers = CPU count - 2
    python scripts/evaluate.py --tables 20 --settings C D E I   # quicker
    python scripts/evaluate.py --f-max 16 --settings A B Bmean C D Ddec E F I --out runs/eval_fmax16
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _objective  # noqa: E402

_objective.from_argv()        # before env.task is imported anywhere
from env.camera_noise import NoisyCameraEnv  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, TAU_RANGE, episode_score  # noqa: E402

TEST_SEED = 20261129          # test tables never overlap the training seeds (those use seed 0)
KE1_TAUS = list(range(10, 17))
KE1_D1 = 0.010
KE1_STAIN_SEED = 7
_W = {}                       # per-worker state


def _init(args_dict):
    import torch
    torch.set_num_threads(1)
    from env.physics_cache import make_env
    _W["env"] = make_env(args_dict["physics"])
    _W["args"] = args_dict
    _W["deciders"] = {}


def _decider(setting: str, tau: float):
    from learning import deciders as D
    a = _W["args"]
    if setting in ("C", "D", "Ddec"):
        if setting not in _W["deciders"]:
            _W["deciders"][setting] = D.WorldModelDecider(str(Path(a["wm_dir"]) / f"wm_{setting[0]}" / "wm.pt"),
                                                          a["encoder"], planner="decode" if setting == "Ddec" else None)
        return _W["deciders"][setting]
    if setting in ("A", "B", "Amean", "Bmean"):
        if setting not in _W["deciders"]:
            _W["deciders"][setting] = D.PolicyDecider(str(Path(a["wm_dir"]) / f"policy_{setting[0]}" / "policy.pt"),
                                                      a["encoder"], mode="mean" if setting.endswith("mean") else "sample")
        return _W["deciders"][setting]
    if setting == "E":
        return D.OracleDecider(tau)
    if setting == "F":
        return D.GreedyOracleDecider(tau)
    if setting == "G":
        return D.ProbeDeepenDecider()
    if setting == "H":
        return D.FixedDeepDecider()
    if setting == "I":
        return D.BayesDecider()
    raise ValueError(setting)


def run_job(job):
    from env.dataset import run_episode
    kind, setting, tau, stain_seeds = job
    env = _W["env"]
    if _W["args"]["camera_noise"]:
        env = NoisyCameraEnv(env, np.random.default_rng([TEST_SEED, int(round(tau * 1e6)), *stain_seeds,
                                                         0 if kind == "episode" else 1]))
    # Policy sampling seed: per table for episodes; for key experiment 1 also per stain, so that repeats
    # with the same tau_B draw different samples.
    seed = int(round(tau * 1e6)) if kind == "episode" else int(round(tau * 1e6)) + 1 + 7919 * stain_seeds[0]
    torch.manual_seed(seed % 2**31)
    decide = _decider(setting, tau)
    if kind == "episode":
        ep = run_episode(env, tau, stain_seeds, decide)
        rec = ep["records"]
        first_on_stain2 = next((r["depth"] for r in rec if r["stain_index"] == 1), None)
        total_force = float(sum(r["mean_force"] for r in rec))
        return {"kind": kind, "setting": setting, "tau": tau, "cleaned": [float(c) for c in ep["cleaned"]],
                "depths": [r["depth"] for r in rec], "stain_index": [r["stain_index"] for r in rec],
                "total_force": total_force, "unsafe": int(sum(r["max_avg_force"] > F_MAX for r in rec)),
                "score": episode_score(ep["cleaned"], total_force), "first_depth_stain2": first_on_stain2}
    # key experiment 1: forced first wipe d1, then the setting's choice
    image = env.reset(tau=tau, stain_seed=stain_seeds[0])
    image_after, info = env.step(KE1_D1)
    record = {"image_before": image, "image_after": image_after, "depth": KE1_D1, "stain_index": 0,
              "removed_fraction": info["removed_fraction"]}
    d2 = float(decide({"image": image_after, "history": [record], "stain_index": 0, "wipe_in_stain": 1}))
    return {"kind": kind, "setting": setting, "tau": tau, "d2": d2, "r1": info["removed_fraction"]}


def summarize(results, settings, out: Path) -> None:
    eps = [r for r in results if r["kind"] == "episode"]
    print(f"\nEpisodes ({len({r['tau'] for r in eps})} test tables, 3 stains each); "
          f"score = stains cleaned - {LAMBDA_FORCE} * total force (max 3)")
    print(f"{'setting':<8} {'score':>7} {'+-':>5} {'cleaned/stain':>14} {'wipes':>6} {'total force':>12} {'unsafe':>7}")
    names = {"A": "A DP", "B": "B DP+h", "Amean": "A mean16", "Bmean": "B mean16", "C": "C WM", "D": "D WM+h",
             "Ddec": "D decode", "E": "E oracle", "F": "F oracle-J", "G": "G probe", "H": "H deep",
             "I": "I Bayes"}
    for s in settings:
        sub = [r for r in eps if r["setting"] == s]
        if not sub:
            continue
        sc = np.array([r["score"] for r in sub])
        print(f"{names.get(s, s):<8} {sc.mean():>7.3f} {sc.std() / np.sqrt(len(sc)):>5.2f} "
              f"{np.mean([np.mean(r['cleaned']) for r in sub]):>14.3f} {np.mean([len(r['depths']) for r in sub]):>6.2f} "
              f"{np.mean([r['total_force'] for r in sub]):>10.1f} N "
              f"{sum(r['unsafe'] for r in sub) / max(1, sum(len(r['depths']) for r in sub)):>7.3f}")
    print("(+- = standard error of the mean score)")

    ke1 = [r for r in results if r["kind"] == "ke1"]
    ke1_mean = {}
    if ke1:
        reps = len([r for r in ke1 if r["setting"] == ke1[0]["setting"] and r["tau"] == ke1[0]["tau"]])
        print(f"\nKey experiment 1: first wipe forced to {100 * KE1_D1:.0f} cm; second depth d2 (cm) vs. tau_B "
              f"(mean over {reps} stain(s); +- = standard error)")
        print(f"{'setting':<8} | " + " ".join(f"{f'{t} N':>11}" for t in KE1_TAUS))
        r1 = [np.mean([r["r1"] for r in ke1 if r["tau"] == t]) for t in KE1_TAUS]
        print(f"{'r(d1)':<8} | " + " ".join(f"{x:>11.3f}" for x in r1))
        for s in settings:
            vals = [100 * np.array([r["d2"] for r in ke1 if r["setting"] == s and r["tau"] == t]) for t in KE1_TAUS]
            if all(len(v) for v in vals):
                ke1_mean[s] = [v.mean() for v in vals]
                print(f"{names.get(s, s):<8} | " + " ".join(
                    f"{v.mean():>6.2f}" + (f" {v.std(ddof=1) / np.sqrt(len(v)):>4.2f}" if len(v) > 1 else " " * 5)
                    for v in vals))

    print("\nKey experiment 2: first depth on the second stain vs. tau (correlation, error vs. oracle)")
    from env.task import oracle_depth
    for s in settings:
        sub = [r for r in eps if r["setting"] == s and r["first_depth_stain2"] is not None]
        if len(sub) > 2:
            t = np.array([r["tau"] for r in sub])
            d = np.array([r["first_depth_stain2"] for r in sub])
            corr = np.corrcoef(d, t)[0, 1] if d.std() > 0 else 0.0
            err = np.mean(np.abs(d - np.array([oracle_depth(x) for x in t])))
            print(f"  {names.get(s, s):<8} corr {corr:>6.3f}, mean |d - oracle| {100 * err:.2f} cm ({len(sub)} tables)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        styles = {"A": "x--", "B": "x-", "Amean": "+--", "Bmean": "+-", "C": "o--", "D": "o-", "Ddec": "s--", "E": "k-", "G": "^:", "H": "v:", "I": "k:"}
        for s in settings:
            if s in ke1_mean:
                axes[0].plot(KE1_TAUS, ke1_mean[s], styles.get(s, "o-"), label=names.get(s, s))
            sub = [r for r in eps if r["setting"] == s and r["first_depth_stain2"] is not None]
            if sub and s in ("C", "D", "I", "E"):
                axes[1].scatter([r["tau"] for r in sub], [100 * r["first_depth_stain2"] for r in sub], s=10,
                                label=names.get(s, s), alpha=0.7)
            sub = [r for r in eps if r["setting"] == s]
            if sub:
                bins = np.linspace(*TAU_RANGE, 5)
                t = np.array([r["tau"] for r in sub])
                sc = np.array([r["score"] for r in sub])
                mid = 0.5 * (bins[1:] + bins[:-1])
                axes[2].plot(mid, [sc[(t >= a) & (t < b)].mean() if ((t >= a) & (t < b)).any() else np.nan
                                   for a, b in zip(bins[:-1], bins[1:])], styles.get(s, "o-"), label=names.get(s, s))
        axes[0].set(xlabel="tau_B (N)", ylabel="d2 (cm)", title="Key exp. 1: first wipe 1 cm changed nothing")
        axes[1].set(xlabel="tau (N)", ylabel="depth (cm)", title="Key exp. 2: first wipe on the 2nd stain")
        axes[2].set(xlabel="tau (N)", ylabel="episode score", title="Score by tau")
        for ax in axes:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "evaluation.png", dpi=100)
        print(f"\nSaved {out / 'evaluation.png'} and {out / 'results.json'}")
    except ImportError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=int, default=100)
    ap.add_argument("--settings", nargs="+", default=["C", "D", "E", "G", "H", "I"])
    ap.add_argument("--wm-dir", default="runs")
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--no-camera-noise", action="store_true", help="noise-free images (as in the first evaluation)")
    ap.add_argument("--ke1-repeats", type=int, default=1, help="stains per tau_B in key experiment 1")
    ap.add_argument("--only-ke1", action="store_true", help="run key experiment 1 only")
    ap.add_argument("--f-max", type=float, default=None, help="test-time safety limit (N); default 22")
    ap.add_argument("--lambda-force", type=float, default=None, help="test-time force price (per N); default 0.05")
    ap.add_argument("--physics", choices=["mujoco", "cached"], default="mujoco",
                    help="mujoco: simulate every wipe; cached: precomputed physics (env/physics_cache.py)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "objective.json").write_text(json.dumps({"f_max": F_MAX, "lambda_force": LAMBDA_FORCE,
                                                          "physics": args.physics}))
    print(f"Objective: F_max = {F_MAX:g} N, lambda = {LAMBDA_FORCE:g} per N")

    rng = np.random.default_rng(TEST_SEED)
    tables = [(float(rng.uniform(*TAU_RANGE)), [int(x) for x in rng.integers(0, 2**31 - 1, 3)]) for _ in range(args.tables)]
    jobs = [] if args.only_ke1 else [("episode", s, tau, seeds) for s in args.settings for tau, seeds in tables]
    jobs += [("ke1", s, float(t), [KE1_STAIN_SEED + k]) for s in args.settings for t in KE1_TAUS
             for k in range(args.ke1_repeats)]
    print(f"{len(jobs)} jobs ({0 if args.only_ke1 else args.tables} tables x {len(args.settings)} settings + key "
          f"experiment 1 with {args.ke1_repeats} stain(s) per tau_B) on {args.workers} workers")
    t0 = time.perf_counter()
    results = []
    if args.physics == "cached":  # build once here, not in every worker
        from env.physics_cache import ensure_physics_cache
        print(f"Physics: cached ({ensure_physics_cache(workers=args.workers)})")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=({"wm_dir": args.wm_dir, "encoder": args.encoder,
                                        "camera_noise": not args.no_camera_noise,
                                        "physics": args.physics},)) as pool:
        futures = [pool.submit(run_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            results.append(f.result())
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                el = time.perf_counter() - t0
                print(f"  {k}/{len(jobs)} jobs, {el / 60:.1f} min elapsed, ~{el / k * (len(jobs) - k) / 60:.1f} min left",
                      flush=True)
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh)
    summarize(results, args.settings, out)


if __name__ == "__main__":
    main()
