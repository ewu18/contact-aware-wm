"""Compare the world models' outcome predictions and planned depths with the Bayes-optimal reference.

The oracle (which knows tau) is not a fair yardstick for a model that only sees the history: after
"1 cm removed nothing" nobody can know whether tau is 13 or 16 N. The fair yardstick is the Bayes
posterior over tau given the same history (the BayesDecider of learning/deciders.py: measured response
curve, uniform prior over TAU_RANGE, Gaussian observation noise 0.03 on the removed fraction).

For every validation state (the image before a logged wipe, with the wipes before it as history) this
script computes, for each world model and planner:
  bias      predicted removal minus the Bayes posterior-predictive removal, at the Bayes depth and
            0.3 cm shallower / deeper (positive = too optimistic)
  depth     planned depth minus the Bayes depth, and the share more than 0.1 cm shallower
  regret    how much expected per-wipe objective J the planned depth loses, judged by the Bayes posterior
States are grouped by what the history says:
  no history            first wipe of a table
  after failure         a later wipe on the same stain (an earlier wipe on it did not clean it)
  new stain             first wipe of the 2nd / 3rd stain (the earlier stains were finished)
Validation episodes of schedules that choose depths from tau (near_oracle) are left out: their depths
carry information that neither the model nor this Bayes reference uses.

Usage:
    python scripts/check_calibration.py --data data/v1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.stain import StainConfig, removal_fraction  # noqa: E402
from env.task import LAMBDA_FORCE, TAU_RANGE, nominal_force, predicted_unsafe  # noqa: E402
from learning.data import episode_schedules, frame_cache  # noqa: E402
from learning.world_model import DEPTH_GRID, LatentStats, LatentWorldModel, predict_removal_grid  # noqa: E402
from train_world_model import Pairs, encode_all, history_index, load_encoder  # noqa: E402

OBS_NOISE = 0.03
TAUS = np.linspace(*TAU_RANGE, 241)
R_GRID = removal_fraction(nominal_force(DEPTH_GRID)[:, None], TAUS[None, :], StainConfig().width)  # (G, T)
COST = LAMBDA_FORCE * nominal_force(DEPTH_GRID)
UNSAFE = predicted_unsafe(DEPTH_GRID)


def bayes_curve(depths, removed) -> np.ndarray:
    """Posterior-predictive removal on DEPTH_GRID given past (depth, removed fraction) pairs."""
    logp = np.zeros_like(TAUS)
    for d, r in zip(depths, removed):
        pred = removal_fraction(nominal_force(d), TAUS, StainConfig().width)
        logp += -0.5 * ((r - pred) / OBS_NOISE) ** 2
    w = np.exp(logp - logp.max())
    return R_GRID @ (w / w.sum())


def best(curve: np.ndarray) -> int:
    J = curve - COST
    J[UNSAFE] = -np.inf
    return int(np.argmax(J))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--wm-dir", default="runs")
    ap.add_argument("--exclude-schedules", nargs="*", default=["near_oracle"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = frame_cache(args.data)
    enc, dec = load_encoder(args.encoder, device)
    models = {}
    for name in ("C", "D"):
        ck = torch.load(Path(args.wm_dir) / f"wm_{name}" / "wm.pt", map_location=device, weights_only=False)
        wm = LatentWorldModel(history=ck["history"], head_sees_latent=ck.get("head_sees_latent", False)).to(device)
        wm.load_state_dict(ck["model"])
        wm.eval()
        models[name] = (wm, ck)
    ck = models["D"][1]
    stats = LatentStats(ck["mean"].to(device), ck["std"].to(device))
    noise = ck.get("camera_noise", False)
    gen = torch.Generator(device=device).manual_seed(777) if noise else None
    z = stats.norm(encode_all(enc, cache["images"], device, generator=gen))[None]     # one noise draw
    pairs = Pairs(cache, z, history_index(cache["pair_episode"]), device, dec, stats)

    schedules = episode_schedules(args.data)
    val_ep = np.asarray(ck["val_episodes"])
    val_ep = val_ep[~np.isin(schedules[val_ep], args.exclude_schedules)]
    ep, st = cache["pair_episode"], cache["pair_stain"]
    groups = {"no history": [], "after failure": [], "new stain": []}
    for p in np.nonzero(np.isin(ep, val_ep))[0]:
        if p == 0 or ep[p - 1] != ep[p]:
            groups["no history"].append(p)
        elif st[p - 1] == st[p]:
            groups["after failure"].append(p)
        else:
            groups["new stain"].append(p)
    print(f"Camera noise: {'on' if noise else 'off'}; {len(val_ep)} validation episodes "
          f"(schedules {', '.join(args.exclude_schedules) or 'none'} left out)")

    step = int(round(0.003 / (DEPTH_GRID[1] - DEPTH_GRID[0])))       # 0.3 cm in grid steps
    for gname, plist in groups.items():
        print(f"\n{gname} ({len(plist)} states)")
        print(f"{'model':<13} {'bias -0.3 cm':>12} {'bias at d*':>11} {'bias +0.3 cm':>13} "
              f"{'depth - d* (cm)':>16} {'share < d* - 0.1 cm':>20} {'regret in J':>12}")
        rows = {k: [] for k in ("C head", "C decode", "D head", "D decode", "bayes_d")}
        for p in plist:
            hist_pairs = [q for q in range(p - 1, -1, -1) if ep[q] == ep[p]][::-1]
            curve = bayes_curve(cache["pair_depth"][hist_pairs], cache["pair_removed"][hist_pairs])
            k_star = best(curve)
            rows["bayes_d"].append(DEPTH_GRID[k_star])
            ks = [max(k_star - step, 0), k_star, min(k_star + step, len(DEPTH_GRID) - 1)]
            b = pairs.batch(torch.tensor([p]), draw=0)
            for name, (wm, _) in models.items():
                for planner in ("head", "decode"):
                    pred = predict_removal_grid(wm, dec, b["z"], stats, b["hist"] if wm.history else None, planner)
                    k = best(pred)
                    regret = (curve[k_star] - COST[k_star]) - (curve[k] - COST[k])
                    rows[f"{name} {planner}"].append([pred[ks[0]] - curve[ks[0]], pred[ks[1]] - curve[ks[1]],
                                                      pred[ks[2]] - curve[ks[2]], DEPTH_GRID[k] - DEPTH_GRID[k_star],
                                                      regret])
        for key in ("C head", "C decode", "D head", "D decode"):
            a = np.array(rows[key])
            print(f"{key:<13} {a[:, 0].mean():>+12.3f} {a[:, 1].mean():>+11.3f} {a[:, 2].mean():>+13.3f} "
                  f"{100 * a[:, 3].mean():>+16.2f} {np.mean(a[:, 3] < -0.001):>20.2f} {a[:, 4].mean():>12.3f}")
        print(f"(Bayes depth d*: mean {100 * np.mean(rows['bayes_d']):.2f} cm)")


if __name__ == "__main__":
    main()
