"""Train the spatial world models C (no history), D (with the spatial memory) and the ablation Ds
(history reduced to the depths and one removed fraction per wipe), and check them offline.

Both use the frozen spatial encoder and mask decoder from scripts/train_patch_encoder.py. A training
sample is a logged wipe: (latent before, action, history of earlier wipes on the table) -> latent
after. Loss: per-pixel cross-entropy between the decoded predicted mask (the predicted next frame)
and the true mask after the wipe, plus a small MSE between the predicted and the encoded latent.

near_oracle episodes are excluded from training: that schedule chooses its depths from the hidden tau
map, so its actions give tau away (see scripts/train_world_model.py). Validation uses episodes
(tables) never seen in training. Every frame is encoded under --noise-draws camera-noise draws; a
training sample picks one at random, checks use draw 0.

Offline checks:
  1. Next-frame prediction. Error of the predicted stain left per patch, summed over the patches and
     divided by the stain before the wipe (0 = perfect; "no change" scores the removed fraction),
     for wipes without history, later wipes on the first spill, and wipes on spills 2-3; the same on
     training tables, to see whether a model memorizes tables instead of using the history. Both
     sets are restricted to the schedules used for training: near_oracle wipes succeed more often
     than a model that cannot see tau may predict, so they would inflate the validation error only.
     Expected: C and D equal without history; D better with it; training and validation close.
  2. Planning. The planner's action from each model against the oracle that knows the tau map
     (oracle_J in the dataset): agreement on which patches to wipe, and the depth error on the patches
     both wipe. Expected: D's depths follow the oracle's once there is history; C's cannot.
A figure with predicted next frames is saved next to the models.

Usage:
    python scripts/train_patch_world_model.py                       # data/patch_v1, runs/patch_encoder
    python scripts/train_patch_world_model.py --eval-only           # repeat the checks with the saved models
    python scripts/train_patch_world_model.py --models Ds           # train only the ablation; C and D are loaded
    python scripts/train_patch_world_model.py --data data/patch_dev --epochs 2 --plan-states 20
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
from learning.data import split_episodes  # noqa: E402
from learning.patch_data import patch_frame_cache  # noqa: E402
from learning.patch_models import read_mask  # noqa: E402
from learning.patch_world_model import (HMAX, LatentMapStats, SpatialWorldModel, action_planes,  # noqa: E402
                                        latent_layout, load_patch_encoder, patch_onehot, plan_action,
                                        predicted_mask, read_removed_fraction)

LATENT_LOSS_WEIGHT = 0.1
SPECS = {"C": None, "D": "image", "Ds": "scalar"}      # model name -> kind of history


@torch.no_grad()
def encode_frames(enc, images: np.ndarray, device, generator=None, stats=None, batch: int = 512,
                  return_noisy: bool = False):
    """Latent maps of the frames under one camera-noise draw; with stats, normalized and in half precision
    (converted batch by batch, so the full-precision latents of all frames never sit in memory at once)."""
    out, observed = [], []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device)
        if generator is not None:
            x = add_camera_noise_torch(x, generator)
        if return_noisy:
            observed.append(x.cpu().numpy())
        z = enc(x)
        out.append(z if stats is None else stats.norm(z).half())
    latents = torch.cat(out)
    return (latents, np.concatenate(observed)) if return_noisy else latents


def history_index(pair_episode: np.ndarray) -> np.ndarray:
    """(P, HMAX) indices of the earlier wipes of the same episode (oldest first), -1 = padding."""
    idx = -np.ones((len(pair_episode), HMAX), dtype=np.int64)
    start = 0
    for p in range(len(pair_episode)):
        if p > 0 and pair_episode[p] != pair_episode[p - 1]:
            start = p
        prev = list(range(start, p))[-HMAX:]
        idx[p, :len(prev)] = prev
    return idx


class PatchPairs:
    """Gathers tensors for sets of wipes. z: (draws, N, C, S, S) normalized latents (half precision)."""

    def __init__(self, cache: dict, z: torch.Tensor, device, dec, stats):
        self.z, self.device = z, device
        self.pb = torch.from_numpy(cache["pair_before"])
        self.pa = torch.from_numpy(cache["pair_after"])
        self.action = torch.from_numpy(cache["pair_action"])
        self.masks = torch.from_numpy(cache["masks"])
        self.hidx = torch.from_numpy(history_index(cache["pair_episode"]))
        self.layout = torch.from_numpy(latent_layout(cache["patch_image"])).to(device)
        # Removed fraction of the spill for every logged wipe, read from its two images, per noise draw.
        self.r_read = torch.stack([torch.cat([
            read_removed_fraction(dec, stats, z[k, self.pb[i:i + 512].to(z.device)].to(device).float(),
                                  z[k, self.pa[i:i + 512].to(z.device)].to(device).float()).cpu()
            for i in range(0, len(self.pb), 512)]) for k in range(z.shape[0])])              # (draws, P)

    def latents(self, draw: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        return self.z[draw.to(self.z.device), frames.to(self.z.device)].to(self.device).float()

    def history(self, p: torch.Tensor, draw: torch.Tensor) -> dict:
        hi = self.hidx[p]
        length = max(1, int((hi >= 0).sum(1).max()))
        hi = hi[:, :length]
        valid = hi >= 0
        hs = hi.clamp(min=0)
        dd = draw[:, None].expand_as(hs)
        v = valid.to(self.device).float()
        b = len(p)
        act = action_planes(self.action[hs].flatten(0, 1).to(self.device), self.layout).unflatten(0, (b, length))
        return {"zb": self.latents(dd, self.pb[hs]) * v[..., None, None, None],
                "za": self.latents(dd, self.pa[hs]) * v[..., None, None, None],
                "act": act * v[..., None, None, None], "valid": v,
                "action": self.action[hs].to(self.device) * v[..., None],
                "r": (self.r_read[dd, hs].to(self.device) * v)[..., None]}

    def batch(self, p, draw: int | None = None) -> dict:
        p = torch.as_tensor(p)
        n_draws = self.z.shape[0]
        k = torch.randint(0, n_draws, (len(p),)) if draw is None else torch.full((len(p),), draw, dtype=torch.long)
        return {"draw": k, "z": self.latents(k, self.pb[p]), "z_next": self.latents(k, self.pa[p]),
                "act": action_planes(self.action[p].to(self.device), self.layout),
                "mask_before": self.masks[self.pb[p]].to(self.device).float() / 255.0,
                "mask_after": self.masks[self.pa[p]].to(self.device).float() / 255.0,
                "hist": self.history(p, k)}


KIND_NAMES = ["no history (first wipe of the table)", "later wipes on the first spill", "wipes on spills 2-3"]


def split_pairs(cache: dict, seed: int, excluded: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train / validation split by episode (the encoder's split): (train wipes, validation wipes, train
    episodes, validation episodes). Training wipes leave out the episodes of the excluded schedules."""
    n_ep = int(cache["episode"].max()) + 1
    train_ep, val_ep = split_episodes(n_ep, seed=seed)
    keep_ep = train_ep[~np.isin(cache["episode_schedule"][train_ep], excluded)]
    pair_ep = cache["pair_episode"]
    return np.flatnonzero(np.isin(pair_ep, keep_ep)), np.flatnonzero(np.isin(pair_ep, val_ep)), train_ep, val_ep


def wipe_kinds(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per wipe: its kind (index into KIND_NAMES) and the frame at the start of its spill (the planner and
    the oracle measure shares of the spill against it)."""
    pair_ep = cache["pair_episode"]
    spill_start = np.zeros(len(pair_ep), dtype=np.int64)
    for p in range(len(pair_ep)):
        same = p > 0 and pair_ep[p] == pair_ep[p - 1] and cache["pair_stain"][p] == cache["pair_stain"][p - 1]
        spill_start[p] = spill_start[p - 1] if same else cache["pair_before"][p]
    first_of_episode = np.r_[True, pair_ep[1:] != pair_ep[:-1]]
    return np.where(first_of_episode, 0, np.where(cache["pair_stain"] == 0, 1, 2)), spill_start


def encode_dataset(cache: dict, enc, device, seed: int, n_draws: int, train_ep: np.ndarray,
                   stats: LatentMapStats | None = None, return_noisy: bool = False):
    """Normalized half-precision latents of every frame under n_draws camera-noise draws, (draws, N, C, S, S),
    and the latent statistics (computed on a sample of training frames unless given)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    train_frames = np.flatnonzero(np.isin(cache["episode"], train_ep))
    sample = np.sort(np.random.default_rng(seed).choice(train_frames, size=min(4000, len(train_frames)), replace=False))
    z_sample = encode_frames(enc, cache["images"][sample], device, gen)     # always drawn, so draw 0 is the same either way
    if stats is None:
        stats = LatentMapStats(z_sample.mean(dim=(0, 2, 3)), z_sample.std(dim=(0, 2, 3)).clamp(min=1e-3))
    del z_sample
    draws = [encode_frames(enc, cache["images"], device, gen, stats, return_noisy=return_noisy)
             for _ in range(n_draws)]
    if return_noisy:
        return torch.stack([d[0] for d in draws]), stats, np.stack([d[1] for d in draws])
    return torch.stack(draws), stats


def saved_stats(out: str | Path, device) -> LatentMapStats | None:
    """Latent statistics of the first saved spatial model in `out` (all models share them), if any."""
    for path in sorted(Path(out).glob("patch_*/*.pt")):
        ck = torch.load(path, map_location=device, weights_only=False)
        if "latent_mean" in ck:
            return LatentMapStats(ck["latent_mean"].to(device), ck["latent_std"].to(device))
    return None


def train_wm(name: str, pairs: PatchPairs, train_p: np.ndarray, dec, stats, args, device, n_patches: int) -> SpatialWorldModel:
    wm = SpatialWorldModel(history=SPECS[name], n_patches=n_patches).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train_p) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1))
    rng = np.random.default_rng(args.seed + list(SPECS).index(name))
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        wm.train()
        perm, tot = rng.permutation(train_p), np.zeros(2)
        n_batches = len(perm) // args.batch
        for i in range(n_batches):
            b = pairs.batch(perm[i * args.batch:(i + 1) * args.batch])
            z_pred = wm(b["z"], b["act"], wm.encode_memory(b["hist"]))
            loss_mask = F.binary_cross_entropy_with_logits(dec(stats.denorm(z_pred)), b["mask_after"])
            loss_latent = F.mse_loss(z_pred, b["z_next"])
            loss = loss_mask + LATENT_LOSS_WEIGHT * loss_latent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += [loss_mask.item(), loss_latent.item()]
        if epoch % 2 == 0 or epoch == args.epochs - 1:
            print(f"  [{name}] epoch {epoch + 1:>3}/{args.epochs}: mask BCE {tot[0] / max(n_batches, 1):.4f}, "
                  f"latent MSE {tot[1] / max(n_batches, 1):.4f}, {time.perf_counter() - t0:.0f} s")
    return wm.eval()


@torch.no_grad()
def prediction_errors(wm, pairs: PatchPairs, idx: np.ndarray, dec, stats, onehot, batch: int = 128) -> dict:
    """Per wipe: L1 error of the predicted stain left per patch / stain before; same for 'no change'."""
    err, base = [], []
    for i in range(0, len(idx), batch):
        b = pairs.batch(idx[i:i + batch], draw=0)
        pred = read_mask(predicted_mask(wm, dec, stats, b["z"], b["act"], wm.encode_memory(b["hist"])))
        s_pred = torch.einsum("bhw,khw->bk", pred, onehot)
        s_after = torch.einsum("bhw,khw->bk", b["mask_after"], onehot)
        s_before = torch.einsum("bhw,khw->bk", b["mask_before"], onehot)
        total = s_before.sum(1).clamp(min=1e-6)
        err.append(((s_pred - s_after).abs().sum(1) / total).cpu().numpy())
        base.append(((s_before - s_after).abs().sum(1) / total).cpu().numpy())
    return {"model": np.concatenate(err), "no_change": np.concatenate(base)}


@torch.no_grad()
def planned_actions(wm, pairs: PatchPairs, idx: np.ndarray, spill_start: np.ndarray, dec, stats, onehot, grid) -> np.ndarray:
    """The planner's action for the state before each wipe in idx (history = the logged earlier wipes)."""
    out = []
    for p in idx:
        b = pairs.batch([p], draw=0)
        first = pairs.latents(torch.zeros(1, dtype=torch.long), torch.tensor([spill_start[p]]))
        initial = float(read_mask(torch.sigmoid(dec(stats.denorm(first)))).sum())
        action, _ = plan_action(wm, dec, stats, b["z"], wm.encode_memory(b["hist"]), pairs.layout, onehot, grid, initial)
        out.append(action)
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/patch_v1")
    ap.add_argument("--encoder", default="runs/patch_encoder/encoder.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise-draws", type=int, default=2)
    ap.add_argument("--exclude-schedules", default="near_oracle", help="comma-separated; '' trains on everything")
    ap.add_argument("--plan-states", type=int, default=300, help="validation states for the planning check")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="load the saved models and only run the checks")
    ap.add_argument("--models", nargs="+", default=["C", "D"], choices=list(SPECS),
                    help="models to train; the other saved models are loaded for the checks")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = patch_frame_cache(args.data)
    enc, dec = load_patch_encoder(args.encoder, device)
    grid = (int(cache["patch_grid"][0]), int(cache["patch_grid"][1]))
    n_patches = grid[0] * grid[1]
    onehot = torch.from_numpy(patch_onehot(cache["patch_image"], n_patches)).to(device)

    pair_ep = cache["pair_episode"]
    excluded = [s for s in args.exclude_schedules.split(",") if s]
    train_p, val_p, train_ep, val_ep = split_pairs(cache, args.seed, excluded)
    print(f"{len(pair_ep)} wipes from {len(train_ep) + len(val_ep)} episodes; training on {len(train_p)} wipes "
          f"(excluded schedules: {excluded or 'none'}), validating on {len(val_p)} wipes of {len(val_ep)} episodes; device: {device}")

    t0 = time.perf_counter()
    to_train = [] if args.eval_only else list(args.models)
    saved = {n: torch.load(Path(args.out) / f"patch_wm_{n}" / "wm.pt", map_location=device, weights_only=False)
             for n in SPECS if n not in to_train and (Path(args.out) / f"patch_wm_{n}" / "wm.pt").exists()}
    n_draws = args.noise_draws if to_train else 1            # the checks use draw 0 only
    # all spatial models share the latent statistics of the first training run
    z, stats = encode_dataset(cache, enc, device, args.seed, n_draws, train_ep, saved_stats(args.out, device))
    print(f"encoded {z.shape[1]} frames under {z.shape[0]} noise draw(s) in {time.perf_counter() - t0:.0f} s "
          f"({z.numel() * 2 / 2**30:.1f} GB of latents on {z.device})")
    pairs = PatchPairs(cache, z, device, dec, stats)
    kind, spill_start = wipe_kinds(cache)
    kind_names = KIND_NAMES

    models = {}
    for name, history in SPECS.items():
        if name in saved:
            models[name] = SpatialWorldModel(history=history, n_patches=n_patches).to(device).eval()
            models[name].load_state_dict(saved[name]["model"])
            continue
        if name not in to_train:
            continue
        print(f"\nTraining world model {name} (history: {history or 'none'})")
        models[name] = train_wm(name, pairs, train_p, dec, stats, args, device, n_patches)
        out = Path(args.out) / f"patch_wm_{name}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": models[name].state_dict(), "history": history, "latent_mean": stats.mean.flatten().cpu(),
                    "latent_std": stats.std.flatten().cpu(), "patch_image": cache["patch_image"],
                    "patch_grid": cache["patch_grid"], "args": vars(args)}, out / "wm.pt")

    # ----- check 1: next-frame prediction -----
    rng = np.random.default_rng(args.seed)
    val_same = val_p[~np.isin(cache["episode_schedule"][pair_ep[val_p]], excluded)]
    val_other = val_p[np.isin(cache["episode_schedule"][pair_ep[val_p]], excluded)]
    train_sample = rng.choice(train_p, size=min(len(train_p), len(val_same)), replace=False)
    print("\nCheck 1: next-frame prediction, error of the predicted stain left per patch / stain before the wipe")
    print(f"  {'':<40} {'wipes':>6} {'no change':>10} " + " ".join(f"{n:>8}" for n in models))
    sets = [("validation tables, training schedules", val_same), ("training tables", np.sort(train_sample))]
    if len(val_other):
        sets.append((f"validation tables, {' / '.join(excluded)} only", val_other))
    for label, idx in sets:
        errs = {n: prediction_errors(models[n], pairs, idx, dec, stats, onehot) for n in models}
        print(f"  {label}:")
        base = next(iter(errs.values()))["no_change"]
        for k, kn in list(enumerate(kind_names)) + [(None, "all")]:
            sel = np.ones(len(idx), dtype=bool) if k is None else kind[idx] == k
            if sel.any():
                print(f"    {kn:<38} {sel.sum():>6} {base[sel].mean():>10.3f} "
                      + " ".join(f"{errs[n]['model'][sel].mean():>8.3f}" for n in models))

    # ----- check 2: planning against the oracle that knows the tau map -----
    plan_idx = np.sort(rng.choice(val_p, size=min(args.plan_states, len(val_p)), replace=False))
    oracle = cache["pair_oracle_J"][plan_idx]
    t0 = time.perf_counter()
    plans = {n: planned_actions(models[n], pairs, plan_idx, spill_start, dec, stats, onehot, grid) for n in models}
    print(f"\nCheck 2: planner vs. the oracle that knows the tau map, on {len(plan_idx)} validation states "
          f"({(time.perf_counter() - t0) / (len(models) * len(plan_idx)):.2f} s per decision)")
    print(f"  {'':<40} {'states':>6}   {'same wipe/skip choice':>22}   {'depth error on shared patches, cm: mean, |.|':>44}")
    for k, kn in list(enumerate(kind_names)) + [(None, "all")]:
        sel = np.ones(len(plan_idx), dtype=bool) if k is None else kind[plan_idx] == k
        if not sel.any():
            continue
        row = f"  {kn:<40} {sel.sum():>6}  "
        for n in models:
            a, o = plans[n][sel], oracle[sel]
            both = (a > 0) & (o > 0)
            agree = np.mean((a > 0) == (o > 0))
            diff = 100 * (a[both] - o[both]) if both.any() else np.zeros(1)
            row += f"   {n}: {agree:.3f}, {diff.mean():+.2f}, {np.abs(diff).mean():.2f}"
        print(row)
    print("  (per model: share of patches with the oracle's wipe/skip choice, then mean and mean absolute depth difference)")

    # ----- figure: predicted next frames -----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    with_history = val_p[kind[val_p] > 0]
    show = with_history[np.linspace(0, len(with_history) - 1, 6).astype(int)] if len(with_history) else val_p[:6]
    b = pairs.batch(show, draw=0)
    with torch.no_grad():
        preds = {n: predicted_mask(models[n], dec, stats, b["z"], b["act"], models[n].encode_memory(b["hist"])).cpu().numpy()
                 for n in models}
    depth_image = np.where(cache["patch_image"] >= 0, cache["pair_action"][show][:, cache["patch_image"].clip(min=0)], 0.0)
    rows = 4 + len(models)
    fig, axes = plt.subplots(rows, len(show), figsize=(2.6 * len(show), 2.5 * rows))
    for col, q in enumerate(show):
        axes[0, col].imshow(cache["images"][cache["pair_before"][q]])
        axes[0, col].set_title(f"before (wipe {int((pairs.hidx[q] >= 0).sum()) + 1} on this table)", fontsize=8)
        axes[1, col].imshow(100 * depth_image[col], vmin=0, vmax=3, cmap="magma")
        axes[1, col].set_title("action: depth per patch (0-3 cm)", fontsize=8)
        axes[2, col].imshow(cache["masks"][cache["pair_after"][q]] / 255.0, vmin=0, vmax=1, cmap="gray_r")
        axes[2, col].set_title("true stain after", fontsize=8)
        for row, n in enumerate(models):
            axes[3 + row, col].imshow(preds[n][col], vmin=0, vmax=1, cmap="gray_r")
            axes[3 + row, col].set_title(f"predicted by {n} (history: {SPECS[n] or 'none'})", fontsize=8)
        axes[rows - 1, col].imshow(cache["episode_tau"][pair_ep[q]].astype(np.float32), vmin=4, vmax=16, cmap="viridis")
        axes[rows - 1, col].set_title("hidden tau map (4-16 N)", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    path = Path(args.out) / "patch_wm_prediction_check.png"
    fig.savefig(path, dpi=90)
    print(f"\nModels in {', '.join(str(Path(args.out) / f'patch_wm_{n}') for n in models)}; saved {path}")


if __name__ == "__main__":
    main()
