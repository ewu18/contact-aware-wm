"""Train the latent world models C (no history) and D (with history), and check them offline.

Both use the frozen encoder and mask decoder from scripts/train_encoder.py. Training pairs are the logged
wipes: (z_before, depth, history) -> z_after. Loss: BCE between the decoded predicted mask and the true
mask after the wipe, plus a small MSE between predicted and encoded latents, plus BCE between the outcome
head (a distribution over the depth the wipe needs, read out as its CDF at d) and the removed fraction
read from the two images (vision only; see learning/world_model.py).

Training data exclude the near_oracle episodes by default. That schedule picks its depth from the
hidden tau (env/dataset.py), so in those episodes the depth carries information about tau that the
model cannot see: at a given depth, wipes succeed more often than they would for a table of unknown
tau, and a model fitted to them is too optimistic about shallow wipes (confounding by the logging
policy). The increasing and random schedules choose depths without tau. --exclude-schedules ""
trains on everything. Validation uses all validation episodes.

Camera noise (env/camera_noise.py): every frame is encoded under --noise-draws independent noise draws,
and each training sample picks one at random. Checks use draw 0. --no-camera-noise turns it off.

Offline checks on validation episodes (tables never seen in training):
  1. Outcome prediction: removed fraction predicted for the depth actually used vs. the simulator truth,
     split into wipes without history (first wipe of an episode) and with history (all later wipes).
     Expected: C and D equal on first wipes; D clearly better once there is history, because the
     history tells it how hard the table is.
  2. Planner decisions at the first wipe of the 2nd and 3rd stain (carry-over, history from earlier
     stains): correlation of the chosen depth with the hidden tau, and error vs. the oracle depth.
     Expected: C's choice does not depend on tau; D's follows it.
  3. First wipe of a new table (no information at all): the predicted removal averaged over states vs.
     the true expected removal under the uniform tau prior, and the planned depth vs. the best one.
     Expected: the outcome head matches the expected curve; reading r from the decoded predicted latent
     does not (the "average next state" problem).
Checks 1-3 are printed for both planners: "head" (outcome head, the default) and "decode".

Usage:
    python scripts/train_world_model.py --data data/v1 --encoder runs/encoder/encoder.pt
    python scripts/train_world_model.py --data data/dev --encoder runs/encoder_dev/encoder.pt --epochs 5
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.camera_noise import add_camera_noise_torch  # noqa: E402
from env.stain import StainConfig, removal_fraction  # noqa: E402
from env.task import LAMBDA_FORCE, TAU_RANGE, nominal_force, oracle_depth, predicted_unsafe  # noqa: E402
from learning.data import episode_schedules, frame_cache, merge_caches, split_episodes  # noqa: E402
from learning.models import ImageEncoder, MaskDecoder  # noqa: E402
from learning.world_model import (DEPTH_GRID, HMAX, LatentStats, LatentWorldModel, plan_depth,  # noqa: E402
                                  predict_removal_grid, read_removal, stain_amount)

LATENT_LOSS_WEIGHT = 0.1
OUTCOME_LOSS_WEIGHT = 1.0
PLANNERS = ("head", "decode")


def load_encoder(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    enc, dec = ImageEncoder().to(device), MaskDecoder().to(device)
    enc.load_state_dict(ck["encoder"])
    dec.load_state_dict(ck["decoder"])
    for m in (enc, dec):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return enc, dec


@torch.no_grad()
def encode_all(enc, images: np.ndarray, device, batch=512, generator=None) -> torch.Tensor:
    """Latents of all frames; with a generator, each frame is seen through one camera-noise draw."""
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device)
        if generator is not None:
            x = add_camera_noise_torch(x, generator)
        out.append(enc(x))
    return torch.cat(out)


def history_index(pair_episode: np.ndarray) -> np.ndarray:
    """(P, HMAX) indices of earlier pairs of the same episode (most recent last), -1 = padding."""
    idx = -np.ones((len(pair_episode), HMAX), dtype=np.int64)
    start = 0
    for p in range(len(pair_episode)):
        if p > 0 and pair_episode[p] != pair_episode[p - 1]:
            start = p
        prev = list(range(start, p))[-HMAX:]
        idx[p, :len(prev)] = prev
    return idx


class Pairs:
    """Gathers training tensors for a set of pair indices.

    z_draws: (K, N, latent) normalized latents of every frame under K camera-noise draws (K = 1 without
    noise). A sample uses one draw for all its frames (current, next, history).
    """
    def __init__(self, cache, z_draws, hidx, device, dec, stats):
        self.c, self.z, self.hidx, self.device = cache, z_draws, torch.from_numpy(hidx), device
        self.K = z_draws.shape[0]
        self.pb = torch.from_numpy(cache["pair_before"])
        self.pa = torch.from_numpy(cache["pair_after"])
        self.d = torch.from_numpy(cache["pair_depth"])[:, None]
        self.masks = torch.from_numpy(cache["masks"])
        # Removed fraction of every logged wipe, read from its two images (vision only), per noise draw.
        zd = z_draws.device
        self.r_read = torch.stack([torch.cat([read_removal(dec, stats, z_draws[k, self.pb[i:i + 512].to(zd)],
                                                           z_draws[k, self.pa[i:i + 512].to(zd)]).cpu()
                                              for i in range(0, len(self.pb), 512)]) for k in range(self.K)])  # (K, P)

    def _z(self, k: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        return self.z[k.to(self.z.device), frames.to(self.z.device)]

    def history(self, p: torch.Tensor, k: torch.Tensor) -> dict:
        hi = self.hidx[p]                                  # (B, HMAX)
        valid = (hi >= 0)
        hs = hi.clamp(min=0)
        kk = k[:, None].expand_as(hs)
        vz = valid[..., None].to(self.z.device)
        return {"d": (self.d[hs] * valid[..., None]).to(self.device),
                "r": (self.r_read[kk, hs][..., None] * valid[..., None]).to(self.device),
                "zb": self._z(kk, self.pb[hs]) * vz,
                "za": self._z(kk, self.pa[hs]) * vz,
                "mask": valid.float().to(self.device)}

    def batch(self, p: torch.Tensor, draw: int | None = None) -> dict:
        """draw=None: a random noise draw per sample (training); an int: that draw for all (checks)."""
        k = torch.randint(0, self.K, (len(p),)) if draw is None else torch.full((len(p),), draw, dtype=torch.long)
        return {"z": self._z(k, self.pb[p]), "z_next": self._z(k, self.pa[p]),
                "d": self.d[p].to(self.device), "mask_after": self.masks[self.pa[p]].to(self.device).float() / 255.0,
                "r": self.r_read[k, p].to(self.device), "hist": self.history(p, k)}


def train_wm(history: bool, pairs: Pairs, train_p: np.ndarray, dec, stats, args, device) -> LatentWorldModel:
    wm = LatentWorldModel(history=history, head_sees_latent=args.head_sees_latent).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(train_p) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        wm.train()
        perm = torch.from_numpy(np.random.permutation(train_p))
        tot, n = 0.0, 0
        for i in range(0, len(perm), args.batch):
            b = pairs.batch(perm[i:i + args.batch])
            h = wm.encode_history(b["hist"]) if history else None
            z_pred = wm(b["z"], b["d"], h)
            loss = (F.binary_cross_entropy_with_logits(dec(stats.denorm(z_pred)), b["mask_after"])
                    + LATENT_LOSS_WEIGHT * F.mse_loss(z_pred, b["z_next"])
                    + OUTCOME_LOSS_WEIGHT * F.binary_cross_entropy(wm.removal_prob(b["z"], b["d"], h), b["r"].clamp(0, 1)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b["d"])
            n += len(b["d"])
        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
            print(f"  [{'D' if history else 'C'}] epoch {epoch + 1:>3}/{args.epochs}: loss {tot / n:.4f}, "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    wm.eval()
    return wm


@torch.no_grad()
def predicted_removal(wm, pairs: Pairs, p: np.ndarray, dec, stats, planner: str) -> np.ndarray:
    out = []
    for i in range(0, len(p), 256):
        b = pairs.batch(torch.from_numpy(p[i:i + 256]), draw=0)
        h = wm.encode_history(b["hist"]) if wm.history else None
        if planner == "head":
            out.append(wm.removal_prob(b["z"], b["d"], h).cpu().numpy())
            continue
        z_pred = wm(b["z"], b["d"], h)
        now = stain_amount(torch.sigmoid(dec(stats.denorm(b["z"]))))
        after = stain_amount(torch.sigmoid(dec(stats.denorm(z_pred))))
        out.append((1.0 - after / now.clamp(min=1e-6)).clamp(0, 1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def outcome_bce(wm, pairs: Pairs, p: np.ndarray) -> float:
    wm.eval()
    total = 0.0
    for i in range(0, len(p), 512):
        b = pairs.batch(torch.from_numpy(p[i:i + 512]), draw=0)
        h = wm.encode_history(b["hist"]) if wm.history else None
        total += F.binary_cross_entropy(wm.removal_prob(b["z"], b["d"], h), b["r"].clamp(0, 1), reduction="sum").item()
    return total / len(p)


def best_depth(expected_r: np.ndarray) -> float:
    J = expected_r - LAMBDA_FORCE * nominal_force(DEPTH_GRID)
    J[predicted_unsafe(DEPTH_GRID)] = -np.inf
    return float(DEPTH_GRID[int(np.argmax(J))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-camera-noise", action="store_true", help="noise-free renders (as before)")
    ap.add_argument("--noise-draws", type=int, default=4, help="camera-noise draws per frame")
    ap.add_argument("--head-sees-latent", action="store_true",
                    help="give the outcome head the current latent too (ablation; it memorizes training tables)")
    ap.add_argument("--extra-data", nargs="*", default=[],
                    help="more episode folders used for training only (e.g. on-policy data); validation stays "
                         "the validation split of --data")
    ap.add_argument("--exclude-schedules", nargs="*", default=["near_oracle"],
                    help="data-collection schedules left out of training (they choose depths from the hidden tau)")
    args = ap.parse_args()
    noise = not args.no_camera_noise
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = frame_cache(args.data)
    enc, dec = load_encoder(args.encoder, device)
    n_ep = int(cache["episode"].max()) + 1
    train_ep, val_ep = split_episodes(n_ep)     # same split as the encoder (same seed)
    schedules = episode_schedules(args.data)
    for extra in args.extra_data:
        cache, extra_ep = merge_caches(cache, frame_cache(extra))
        train_ep = np.concatenate([train_ep, extra_ep])
        schedules = np.concatenate([schedules, episode_schedules(extra)])
    n_ep = int(cache["episode"].max()) + 1
    train_frames = np.isin(cache["episode"], train_ep)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1) if noise else None
    z_raw = torch.stack([encode_all(enc, cache["images"], device, generator=gen)
                         for _ in range(args.noise_draws if noise else 1)])        # (K, N, latent)
    tf = torch.from_numpy(train_frames).to(device)
    stats = LatentStats(z_raw[0, tf].mean(0), z_raw[0, tf].std(0) + 1e-6)
    pairs = Pairs(cache, stats.norm(z_raw), history_index(cache["pair_episode"]), device, dec, stats)
    r_err = (pairs.r_read[0].numpy() - cache["pair_removed"]).__abs__().mean()
    print(f"Camera noise: {'on, ' + str(args.noise_draws) + ' draws per frame' if noise else 'off'}")
    print(f"Removed fraction read from the images (history feature): MAE {r_err:.3f} vs. simulator truth")
    excluded = [e for e in train_ep if schedules[e] in set(args.exclude_schedules)]
    train_p = np.nonzero(np.isin(cache["pair_episode"], np.setdiff1d(train_ep, excluded)))[0]
    print("Training episodes by schedule: " + ", ".join(f"{s} {int(np.sum(schedules[train_ep] == s))}"
                                                        for s in np.unique(schedules[train_ep]))
          + f"; excluded from training: {len(excluded)} ({', '.join(args.exclude_schedules) or 'none'})")
    val_p = np.nonzero(np.isin(cache["pair_episode"], val_ep))[0]
    print(f"{len(cache['pair_before'])} wipes ({len(train_p)} train / {len(val_p)} val) from {n_ep} episodes; "
          f"device: {device}")

    models = {}
    for name, history in (("C", False), ("D", True)):
        print(f"Training world model {name} ({'with' if history else 'no'} history)")
        models[name] = train_wm(history, pairs, train_p, dec, stats, args, device)
        bce = {k: outcome_bce(models[name], pairs, idx) for k, idx in (("train", train_p), ("val", val_p))}
        print(f"  outcome head BCE: train {bce['train']:.4f}, validation {bce['val']:.4f} "
              f"(a much lower train value means memorized tables)")
        out = Path(args.out) / f"wm_{name}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": models[name].state_dict(), "history": history, "mean": stats.mean.cpu(),
                    "std": stats.std.cpu(), "encoder": args.encoder, "val_episodes": val_ep,
                    "camera_noise": noise, "planner": "head", "head_sees_latent": args.head_sees_latent},
                   out / "wm.pt")

    # ----- check 1: outcome prediction -----
    r_true = cache["pair_removed"][val_p]
    has_hist = np.array([cache["pair_episode"][p - 1] == cache["pair_episode"][p] if p > 0 else False
                         for p in val_p])
    print("\nCheck 1: removed fraction predicted for the depth actually used (validation tables)")
    print(f"{'model':<13} {'first wipe (no history): MAE':>30} {'later wipes (history): MAE':>28} {'corr (all)':>11}")
    preds = {}
    for name, wm in models.items():
        for planner in PLANNERS:
            r_hat = predicted_removal(wm, pairs, val_p, dec, stats, planner)
            preds[name, planner] = r_hat
            print(f"{name + ' ' + planner:<13} {np.abs(r_hat - r_true)[~has_hist].mean():>30.3f} "
                  f"{np.abs(r_hat - r_true)[has_hist].mean():>28.3f} {np.corrcoef(r_hat, r_true)[0, 1]:>11.3f}")
    print("(An all-or-nothing outcome cannot be predicted exactly from no information, so the first-wipe MAE stays "
          "high; check 3 tests whether the prediction is right on average.)")

    # ----- check 2: planner decisions at the first wipe of a later stain -----
    first_of_later = np.array([cache["pair_stain"][p] > 0 and (cache["pair_stain"][p - 1] != cache["pair_stain"][p])
                               for p in val_p])
    sel = val_p[first_of_later]
    taus = cache["pair_tau"][sel]
    oracle = np.array([oracle_depth(t) for t in taus])
    print(f"\nCheck 2: planner's depth at the first wipe of the 2nd/3rd stain ({len(sel)} validation states)")
    print(f"{'model':<13} {'corr(depth, tau)':>17} {'MAE vs oracle (cm)':>19} {'mean depth (cm)':>16} "
          f"{'share below oracle - 0.1 cm':>28}")
    chosen = {}
    for name, wm in models.items():
        for planner in PLANNERS:
            ds = []
            for p in sel:
                b = pairs.batch(torch.tensor([p]), draw=0)
                ds.append(plan_depth(wm, dec, b["z"], stats, b["hist"] if wm.history else None, planner)[0])
            ds = np.array(ds)
            chosen[name, planner] = ds
            corr = np.corrcoef(ds, taus)[0, 1] if ds.std() > 0 else 0.0
            print(f"{name + ' ' + planner:<13} {corr:>17.3f} {100 * np.abs(ds - oracle).mean():>19.2f} "
                  f"{100 * ds.mean():>16.2f} {np.mean(ds < oracle - 0.001):>28.2f}")
    print(f"{'oracle':<13} {'1.000':>17} {'0.00':>19} {100 * oracle.mean():>16.2f}")

    # ----- check 3: the first wipe of a new table -----
    first = val_p[~has_hist]
    taus_prior = np.linspace(*TAU_RANGE, 241)
    expected = removal_fraction(nominal_force(DEPTH_GRID)[:, None], taus_prior[None, :], StainConfig().width).mean(1)
    show = [0.010, 0.015, 0.020, 0.025]
    cols = [int(np.argmin(np.abs(DEPTH_GRID - x))) for x in show]
    print(f"\nCheck 3: first wipe of a new table ({len(first)} validation states, no history): predicted removal "
          f"averaged over states vs. the expected removal under the uniform tau prior")
    print(f"{'':<13} " + " ".join(f"{f'r({100 * x:.1f} cm)':>11}" for x in show) + f" {'planned depth (cm)':>19}")
    print(f"{'expected':<13} " + " ".join(f"{expected[c]:>11.3f}" for c in cols) +
          f" {100 * best_depth(expected):>13.2f} (best)")
    for name, wm in models.items():
        for planner in PLANNERS:
            curves, ds = [], []
            for p in first:
                b = pairs.batch(torch.tensor([p]), draw=0)
                hist = b["hist"] if wm.history else None
                curves.append(predict_removal_grid(wm, dec, b["z"], stats, hist, planner))
                ds.append(plan_depth(wm, dec, b["z"], stats, hist, planner)[0])
            mean_curve = np.mean(curves, axis=0)
            print(f"{name + ' ' + planner:<13} " + " ".join(f"{mean_curve[c]:>11.3f}" for c in cols) +
                  f" {100 * np.mean(ds):>13.2f} +- {100 * np.std(ds):.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, name in zip(axes[:2], ("C", "D")):
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.scatter(r_true[~has_hist], preds[name, "head"][~has_hist], s=6, alpha=0.5, label="first wipe")
            ax.scatter(r_true[has_hist], preds[name, "head"][has_hist], s=6, alpha=0.5, label="with history")
            ax.set(xlabel="true removed fraction", ylabel="predicted (outcome head)",
                   title=f"world model {name}: outcome prediction")
            ax.legend(fontsize=8)
        order = np.argsort(taus)
        axes[2].plot(taus[order], 100 * oracle[order], "k-", label="oracle")
        for name, st in (("C", "o"), ("D", "s")):
            axes[2].scatter(taus, 100 * chosen[name, "head"], s=10, marker=st, alpha=0.6, label=name)
        axes[2].set(xlabel="hidden tau (N)", ylabel="planned depth (cm)", title="first wipe of a later stain")
        axes[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(Path(args.out) / "world_model_check.png", dpi=100)
        print(f"\nSaved {Path(args.out) / 'world_model_check.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
