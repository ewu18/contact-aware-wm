"""Train the shared image encoder with a stain-mask decoder, and check that it reads action outcomes.

The encoder maps an overhead image to a latent z; the decoder reconstructs the stain mask from z. The
key check is whether the latent keeps the action outcome: for each wipe in the validation episodes we
estimate the removed fraction from the decoded masks before and after the wipe,
    r_hat = 1 - sum(mask_after) / sum(mask_before),
and compare it with the true removed fraction from the simulator.

Images are seen through the noisy camera model (env/camera_noise.py), redrawn for every batch, unless
--no-camera-noise is given. Validation uses one fixed noise draw.

Usage:
    python scripts/train_encoder.py --data data/v1                  # GPU if available
    python scripts/train_encoder.py --data data/dev --epochs 5      # quick test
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
from learning.data import frame_cache, split_episodes  # noqa: E402
from learning.models import ImageEncoder, MaskDecoder  # noqa: E402

READ_THRESHOLD = 0.05


def amount(masks: np.ndarray) -> np.ndarray:
    """Stain amount in each decoded mask, ignoring faint values (< READ_THRESHOLD)."""
    return np.where(masks > READ_THRESHOLD, masks, 0.0).sum(axis=(1, 2))


@torch.no_grad()
def decode_masks(enc, dec, images: np.ndarray, device, batch=256, noise_seed=None) -> np.ndarray:
    """Decoded masks; with noise_seed, images are first seen through the camera noise (fixed draw)."""
    gen = torch.Generator(device=device).manual_seed(noise_seed) if noise_seed is not None else None
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device)
        if gen is not None:
            x = add_camera_noise_torch(x, gen)
        out.append(torch.sigmoid(dec(enc(x))).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/v1")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="runs/encoder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-camera-noise", action="store_true", help="train and validate on noise-free renders")
    args = p.parse_args()
    noise = not args.no_camera_noise
    val_seed = 12345 if noise else None
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    cache = frame_cache(args.data)
    n_ep = int(cache["episode"].max()) + 1
    train_ep, val_ep = split_episodes(n_ep)
    train_idx = np.nonzero(np.isin(cache["episode"], train_ep))[0]
    val_idx = np.nonzero(np.isin(cache["episode"], val_ep))[0]
    print(f"{len(cache['images'])} frames from {n_ep} episodes ({len(train_ep)} train / {len(val_ep)} val), "
          f"cache ready in {time.perf_counter() - t0:.0f} s; device: {device}; camera noise: {'on' if noise else 'off'}")

    images = torch.from_numpy(cache["images"])
    masks = torch.from_numpy(cache["masks"])
    enc, dec = ImageEncoder().to(device), MaskDecoder().to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(train_idx) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    for epoch in range(args.epochs):
        enc.train(), dec.train()
        perm = np.random.permutation(train_idx)
        total, n = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = torch.from_numpy(perm[i:i + args.batch])
            x = images[idx].to(device, non_blocking=True)
            if noise:
                x = add_camera_noise_torch(x)
            y = masks[idx].to(device, non_blocking=True).float() / 255.0
            loss = F.binary_cross_entropy_with_logits(dec(enc(x)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            n += len(idx)
        enc.eval(), dec.eval()
        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
            pv = decode_masks(enc, dec, cache["images"][val_idx], device, noise_seed=val_seed)
            mae = np.abs(pv - cache["masks"][val_idx] / 255.0).mean()
            print(f"epoch {epoch + 1:>3}/{args.epochs}: train BCE {total / n:.4f}, val mask MAE {mae:.4f}, "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)

    # ----- evaluation on validation episodes (only those frames are decoded, to keep memory small) -----
    pred = decode_masks(enc, dec, cache["images"][val_idx], device, noise_seed=val_seed)
    true = cache["masks"][val_idx].astype(np.float32) / 255.0
    local = {g: k for k, g in enumerate(val_idx)}          # global frame index -> row in pred / true
    amount_true = true.sum(axis=(1, 2))
    amount_pred = amount(pred)
    stained = amount_true > 50  # frames with a visible stain (> ~50 px worth)
    rel_amount_err = np.abs(amount_pred[stained] - amount_true[stained]) / amount_true[stained]
    iou = []
    for k in np.nonzero(stained)[0]:
        a, b = pred[k] > 0.5, true[k] > 0.5
        if b.sum() >= 20:  # skip faded stains whose true mask has (almost) no pixel above 0.5
            iou.append((a & b).sum() / max((a | b).sum(), 1))
    vp = np.isin(cache["pair_episode"], val_ep)
    before = np.array([local[g] for g in cache["pair_before"][vp]])
    after = np.array([local[g] for g in cache["pair_after"][vp]])
    r_hat = 1.0 - amount_pred[after] / np.maximum(amount_pred[before], 1e-6)
    r_true = cache["pair_removed"][vp]
    r_img = 1.0 - amount_true[after] / np.maximum(amount_true[before], 1e-6)  # what a perfect decoder would read
    print(f"\nValidation (episodes never seen in training; camera noise {'on' if noise else 'off'}):")
    print(f"  mask MAE {np.abs(pred - true).mean():.4f}; IoU of stain (> 0.5) {np.mean(iou):.3f} "
          f"over {len(iou)} frames with a dark stain")
    print(f"  remaining amount: median relative error {np.median(rel_amount_err):.3f}, "
          f"90th percentile {np.percentile(rel_amount_err, 90):.3f}")
    print(f"  removed fraction read from the latent vs. simulator truth over {vp.sum()} wipes: "
          f"MAE {np.abs(r_hat - r_true).mean():.3f}, correlation {np.corrcoef(r_hat, r_true)[0, 1]:.3f}")
    print(f"  (same, read from the true image masks: MAE {np.abs(r_img - r_true).mean():.3f} "
          f"— the floor set by rendering the stain grid into 128 x 128 pixels)")
    small = r_true < 0.02
    if small.sum() > 5:
        print(f"  resolution near zero: over {small.sum()} wipes that removed < 2 %, the read value has "
              f"std {r_hat[small].std():.3f} (corr with truth {np.corrcoef(r_hat[small], r_true[small])[0, 1]:.2f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict(), "args": vars(args), "camera_noise": noise,
                "val_episodes": val_ep}, out / "encoder.pt")
    print(f"\nSaved {out / 'encoder.pt'}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = np.nonzero(stained)[0][:: max(1, stained.sum() // 6)][:6]
        fig, axes = plt.subplots(3, len(show) + 1, figsize=(2.6 * (len(show) + 1), 7.8))
        for c, k in enumerate(show):
            axes[0, c].imshow(cache["images"][val_idx[k]])
            axes[1, c].imshow(true[k], vmin=0, vmax=1, cmap="copper_r")
            axes[2, c].imshow(pred[k], vmin=0, vmax=1, cmap="copper_r")
            for r in range(3):
                axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
        for r, label in enumerate(["image", "true mask", "decoded mask"]):
            axes[r, 0].set_ylabel(label)
        gs = axes[0, -1].get_gridspec()
        for a in axes[:, -1]:
            a.remove()
        ax = fig.add_subplot(gs[:, -1])
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.scatter(r_true, r_hat, s=6, alpha=0.6)
        ax.set(xlabel="true removed fraction", ylabel="read from latent", title="action outcome")
        fig.tight_layout()
        fig.savefig(out / "encoder_check.png", dpi=100)
        print(f"Saved {out / 'encoder_check.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
