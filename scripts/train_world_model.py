"""Train the latent world models C (no history) and D (with history), and check them offline.

Both use the frozen encoder and mask decoder from scripts/train_encoder.py. Training pairs are the logged
wipes: (z_before, depth, history) -> z_after. Loss: BCE between the decoded predicted mask and the true
mask after the wipe, plus a small MSE between predicted and encoded latents.

Offline checks on validation episodes (tables never seen in training):
  1. Outcome prediction: removed fraction predicted for the depth actually used vs. the simulator truth,
     split into wipes without history (first wipe of an episode) and with history (all later wipes).
     Expected: C and D equal on first wipes; D clearly better once there is history, because the
     history tells it how hard the table is.
  2. Planner decisions at the first wipe of the 2nd and 3rd stain (carry-over, history from earlier
     stains): correlation of the chosen depth with the hidden tau, and error vs. the oracle depth.
     Expected: C's choice does not depend on tau; D's follows it.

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
from env.task import oracle_depth  # noqa: E402
from learning.data import frame_cache, split_episodes  # noqa: E402
from learning.models import ImageEncoder, MaskDecoder  # noqa: E402
from learning.world_model import (HMAX, LatentStats, LatentWorldModel, plan_depth, read_removal,  # noqa: E402
                                  stain_amount)

LATENT_LOSS_WEIGHT = 0.1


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
def encode_all(enc, images: np.ndarray, device, batch=512) -> torch.Tensor:
    return torch.cat([enc(torch.from_numpy(images[i:i + batch]).to(device)) for i in range(0, len(images), batch)])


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
    """Gathers training tensors for a set of pair indices."""
    def __init__(self, cache, z_norm, hidx, device, dec, stats):
        self.c, self.z, self.hidx, self.device = cache, z_norm, torch.from_numpy(hidx), device
        self.pb = torch.from_numpy(cache["pair_before"])
        self.pa = torch.from_numpy(cache["pair_after"])
        self.d = torch.from_numpy(cache["pair_depth"])[:, None]
        self.masks = torch.from_numpy(cache["masks"])
        # Removed fraction of every logged wipe, read from its two images (vision only).
        self.r_read = torch.cat([read_removal(dec, stats, z_norm[self.pb[i:i + 512].to(z_norm.device)],
                                              z_norm[self.pa[i:i + 512].to(z_norm.device)]).cpu()
                                 for i in range(0, len(self.pb), 512)])[:, None]

    def history(self, p: torch.Tensor) -> dict:
        hi = self.hidx[p]                                  # (B, HMAX)
        valid = (hi >= 0)
        hs = hi.clamp(min=0)
        return {"d": (self.d[hs] * valid[..., None]).to(self.device),
                "r": (self.r_read[hs] * valid[..., None]).to(self.device),
                "zb": self.z[self.pb[hs].to(self.z.device)] * valid[..., None].to(self.z.device),
                "za": self.z[self.pa[hs].to(self.z.device)] * valid[..., None].to(self.z.device),
                "mask": valid.float().to(self.device)}

    def batch(self, p: torch.Tensor) -> dict:
        return {"z": self.z[self.pb[p].to(self.z.device)], "z_next": self.z[self.pa[p].to(self.z.device)],
                "d": self.d[p].to(self.device), "mask_after": self.masks[self.pa[p]].to(self.device).float() / 255.0,
                "hist": self.history(p)}


def train_wm(history: bool, pairs: Pairs, train_p: np.ndarray, dec, stats, args, device) -> LatentWorldModel:
    wm = LatentWorldModel(history=history).to(device)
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
                    + LATENT_LOSS_WEIGHT * F.mse_loss(z_pred, b["z_next"]))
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
def predicted_removal(wm, pairs: Pairs, p: np.ndarray, dec, stats) -> np.ndarray:
    out = []
    for i in range(0, len(p), 256):
        b = pairs.batch(torch.from_numpy(p[i:i + 256]))
        h = wm.encode_history(b["hist"]) if wm.history else None
        z_pred = wm(b["z"], b["d"], h)
        now = stain_amount(torch.sigmoid(dec(stats.denorm(b["z"]))))
        after = stain_amount(torch.sigmoid(dec(stats.denorm(z_pred))))
        out.append((1.0 - after / now.clamp(min=1e-6)).clamp(0, 1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = frame_cache(args.data)
    enc, dec = load_encoder(args.encoder, device)
    n_ep = int(cache["episode"].max()) + 1
    train_ep, val_ep = split_episodes(n_ep)     # same split as the encoder (same seed)
    train_frames = np.isin(cache["episode"], train_ep)
    z_raw = encode_all(enc, cache["images"], device)
    stats = LatentStats(z_raw[torch.from_numpy(train_frames).to(device)].mean(0),
                        z_raw[torch.from_numpy(train_frames).to(device)].std(0) + 1e-6)
    z_norm = stats.norm(z_raw)
    pairs = Pairs(cache, z_norm, history_index(cache["pair_episode"]), device, dec, stats)
    r_err = (pairs.r_read[:, 0].numpy() - cache["pair_removed"]).__abs__().mean()
    print(f"Removed fraction read from the images (history feature): MAE {r_err:.3f} vs. simulator truth")
    train_p = np.nonzero(np.isin(cache["pair_episode"], train_ep))[0]
    val_p = np.nonzero(np.isin(cache["pair_episode"], val_ep))[0]
    print(f"{len(cache['pair_before'])} wipes ({len(train_p)} train / {len(val_p)} val) from {n_ep} episodes; "
          f"device: {device}")

    models = {}
    for name, history in (("C", False), ("D", True)):
        print(f"Training world model {name} ({'with' if history else 'no'} history)")
        models[name] = train_wm(history, pairs, train_p, dec, stats, args, device)
        out = Path(args.out) / f"wm_{name}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": models[name].state_dict(), "history": history, "mean": stats.mean.cpu(),
                    "std": stats.std.cpu(), "encoder": args.encoder, "val_episodes": val_ep}, out / "wm.pt")

    # ----- check 1: outcome prediction -----
    r_true = cache["pair_removed"][val_p]
    has_hist = np.array([cache["pair_episode"][p - 1] == cache["pair_episode"][p] if p > 0 else False
                         for p in val_p])
    print("\nCheck 1: removed fraction predicted for the depth actually used (validation tables)")
    print(f"{'model':<6} {'first wipe (no history): MAE':>30} {'later wipes (history): MAE':>28} {'corr (all)':>11}")
    preds = {}
    for name, wm in models.items():
        r_hat = predicted_removal(wm, pairs, val_p, dec, stats)
        preds[name] = r_hat
        print(f"{name:<6} {np.abs(r_hat - r_true)[~has_hist].mean():>30.3f} "
              f"{np.abs(r_hat - r_true)[has_hist].mean():>28.3f} {np.corrcoef(r_hat, r_true)[0, 1]:>11.3f}")

    # ----- check 2: planner decisions at the first wipe of a later stain -----
    first_of_later = np.array([cache["pair_stain"][p] > 0 and (cache["pair_stain"][p - 1] != cache["pair_stain"][p])
                               for p in val_p])
    sel = val_p[first_of_later]
    taus = cache["pair_tau"][sel]
    oracle = np.array([oracle_depth(t) for t in taus])
    print(f"\nCheck 2: planner's depth at the first wipe of the 2nd/3rd stain ({len(sel)} validation states)")
    print(f"{'model':<6} {'corr(depth, tau)':>17} {'MAE vs oracle (cm)':>19} {'mean depth (cm)':>16}")
    chosen = {}
    for name, wm in models.items():
        ds = []
        for p in sel:
            b = pairs.batch(torch.tensor([p]))
            ds.append(plan_depth(wm, dec, b["z"], stats, b["hist"] if wm.history else None)[0])
        ds = np.array(ds)
        chosen[name] = ds
        corr = np.corrcoef(ds, taus)[0, 1] if ds.std() > 0 else 0.0
        print(f"{name:<6} {corr:>17.3f} {100 * np.abs(ds - oracle).mean():>19.2f} {100 * ds.mean():>16.2f}")
    print(f"oracle {'1.000':>17} {'0.00':>19} {100 * oracle.mean():>16.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, name in zip(axes[:2], ("C", "D")):
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.scatter(r_true[~has_hist], preds[name][~has_hist], s=6, alpha=0.5, label="first wipe")
            ax.scatter(r_true[has_hist], preds[name][has_hist], s=6, alpha=0.5, label="with history")
            ax.set(xlabel="true removed fraction", ylabel="predicted", title=f"world model {name}: outcome prediction")
            ax.legend(fontsize=8)
        order = np.argsort(taus)
        axes[2].plot(taus[order], 100 * oracle[order], "k-", label="oracle")
        for name, st in (("C", "o"), ("D", "s")):
            axes[2].scatter(taus, 100 * chosen[name], s=10, marker=st, alpha=0.6, label=name)
        axes[2].set(xlabel="hidden tau (N)", ylabel="planned depth (cm)", title="first wipe of a later stain")
        axes[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(Path(args.out) / "world_model_check.png", dpi=100)
        print(f"\nSaved {Path(args.out) / 'world_model_check.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
