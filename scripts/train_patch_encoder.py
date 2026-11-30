"""Train the shared spatial encoder with a stain-mask decoder, and check what it reads per patch.

The encoder maps an overhead image to a latent feature map z (16 x 32 x 32); the decoder reconstructs
the stain mask from z. The models of the spatial task act per patch, so the checks are per patch:
  * stain amount in each patch, read from the decoded mask, against the true amount;
  * for each wipe, the fraction removed in each patch that held stain, read from the decoded masks
    before and after, against the true fraction (this is the action outcome the memory is built from);
  * whether a patch holds stain at all (the decision "wipe here or skip").

Images are seen through the noisy camera model (env/camera_noise.py), redrawn for every batch.
Validation uses one fixed noise draw and episodes (tables) never seen in training.

Usage:
    python scripts/train_patch_encoder.py --data data/patch_v1            # GPU if available
    python scripts/train_patch_encoder.py --data data/patch_dev --epochs 3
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
from learning.patch_data import patch_frame_cache, patch_sums  # noqa: E402
from learning.patch_models import READ_THRESHOLD, SpatialDecoder, SpatialEncoder  # noqa: E402

MIN_SHARE = 0.01     # a patch "holds stain" if it has at least this share of the frame's stain


@torch.no_grad()
def decode_masks(enc, dec, images: np.ndarray, device, batch: int = 256, noise_seed: int | None = None) -> np.ndarray:
    gen = torch.Generator(device=device).manual_seed(noise_seed) if noise_seed is not None else None
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device)
        if gen is not None:
            x = add_camera_noise_torch(x, gen)
        out.append(torch.sigmoid(dec(enc(x))).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/patch_v1")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="runs/patch_encoder")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    cache = patch_frame_cache(args.data)
    images, masks, frame_ep = cache["images"], cache["masks"], cache["episode"]
    patch_image = cache["patch_image"]
    n_patches = int(cache["patch_grid"][0]) * int(cache["patch_grid"][1])
    n_ep = int(frame_ep.max()) + 1
    train_ep, val_ep = split_episodes(n_ep, seed=args.seed)
    tr = np.flatnonzero(np.isin(frame_ep, train_ep))
    va = np.flatnonzero(np.isin(frame_ep, val_ep))
    print(f"{len(images)} frames, {len(cache['pair_before'])} wipes from {n_ep} episodes ({len(train_ep)} train / "
          f"{len(val_ep)} val), cache ready in {time.perf_counter() - t0:.0f} s; device: {device}")

    enc, dec = SpatialEncoder().to(device), SpatialDecoder().to(device)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1))
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        enc.train(), dec.train()
        perm, total = rng.permutation(tr), 0.0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            idx = np.sort(perm[i:i + args.batch])
            x = add_camera_noise_torch(torch.from_numpy(images[idx]).to(device))
            y = torch.from_numpy(masks[idx]).to(device).float() / 255.0
            loss = F.binary_cross_entropy_with_logits(dec(enc(x)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % 2 == 0 or epoch == args.epochs - 1:
            enc.eval(), dec.eval()
            sub = va[:: max(1, len(va) // 1000)]
            pred = decode_masks(enc, dec, images[sub], device, noise_seed=1)
            mae = np.abs(pred - masks[sub] / 255.0).mean()
            print(f"epoch {epoch + 1:>3}/{args.epochs}: train BCE {total / max(1, len(perm) // args.batch):.4f}, "
                  f"val mask MAE {mae:.4f}, {time.perf_counter() - t0:.0f} s")

    # ----- validation on unseen tables -----
    enc.eval(), dec.eval()
    pred = decode_masks(enc, dec, images[va], device, noise_seed=1)
    true = masks[va] / 255.0
    read = np.where(pred > READ_THRESHOLD, pred, 0.0)
    print("\nValidation (tables never seen in training, noisy camera):")
    print(f"  mask MAE {np.abs(pred - true).mean():.4f}; on stained pixels (true > 0.05) {np.abs(pred - true)[true > 0.05].mean():.4f}")

    a_pred, a_true = patch_sums(read, patch_image, n_patches), patch_sums(true, patch_image, n_patches)
    tot = a_true.sum(1, keepdims=True)
    scale = np.maximum(tot, 1e-6)
    keep = tot[:, 0] > 5                      # frames that still show stain (5 pixels' worth)
    share_error = (np.abs(a_pred - a_true) / scale)[keep]
    print(f"  stain amount per patch, as a share of the frame's stain: MAE {share_error.mean():.4f}")
    holds_true = a_true >= MIN_SHARE * scale
    holds_pred = a_pred >= MIN_SHARE * np.maximum(a_pred.sum(1, keepdims=True), 1e-6)
    print(f"  'patch holds stain' (>= {MIN_SHARE:.0%} of the frame's stain): agreement {np.mean(holds_true[keep] == holds_pred[keep]):.4f} "
          f"(stained patches missed {np.mean(~holds_pred[keep][holds_true[keep]]):.4f}, clean patches flagged {np.mean(holds_pred[keep][~holds_true[keep]]):.4f})")

    where = {f: k for k, f in enumerate(va)}
    pairs = np.flatnonzero(np.isin(cache["pair_episode"], val_ep))
    b = np.array([where[f] for f in cache["pair_before"][pairs]])
    a = np.array([where[f] for f in cache["pair_after"][pairs]])
    big = a_true[b] >= 0.03 * a_true[b].sum(1, keepdims=True)          # patches with a real share of the stain
    r_true = 1.0 - a_true[a][big] / a_true[b][big]
    r_pred = np.clip(1.0 - a_pred[a][big] / np.maximum(a_pred[b][big], 1e-6), 0.0, 1.0)
    print(f"  removed fraction PER PATCH read from the images vs. truth, over {big.sum()} patch-wipes of {len(pairs)} wipes: "
          f"MAE {np.abs(r_pred - r_true).mean():.4f}, correlation {np.corrcoef(r_pred, r_true)[0, 1]:.4f}")
    whole_true = 1.0 - a_true[a].sum(1) / np.maximum(a_true[b].sum(1), 1e-6)
    whole_pred = np.clip(1.0 - a_pred[a].sum(1) / np.maximum(a_pred[b].sum(1), 1e-6), 0.0, 1.0)
    print(f"  removed fraction of the whole spill: MAE {np.abs(whole_pred - whole_true).mean():.4f}, "
          f"correlation {np.corrcoef(whole_pred, whole_true)[0, 1]:.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict(), "args": vars(args),
                "patch_image": patch_image, "patch_grid": cache["patch_grid"]}, out / "encoder.pt")
    print(f"\nSaved {out / 'encoder.pt'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    show = pairs[np.linspace(0, len(pairs) - 1, 6).astype(int)]
    edges = np.zeros(patch_image.shape, dtype=bool)            # pixels where the patch changes
    edges[:, 1:] |= patch_image[:, 1:] != patch_image[:, :-1]
    edges[1:, :] |= patch_image[1:, :] != patch_image[:-1, :]
    fig, axes = plt.subplots(4, 6, figsize=(15, 10))
    for col, q in enumerate(show):
        fb, fa = cache["pair_before"][q], cache["pair_after"][q]
        axes[0, col].imshow(images[fb])
        axes[0, col].set_title(f"before ({cache['episode_schedule'][cache['pair_episode'][q]]})", fontsize=9)
        axes[1, col].imshow(images[fa])
        axes[1, col].set_title("after", fontsize=9)
        axes[2, col].imshow(masks[fa] / 255.0, vmin=0, vmax=1, cmap="gray_r")
        axes[2, col].set_title("true stain after", fontsize=9)
        axes[3, col].imshow(pred[where[fa]], vmin=0, vmax=1, cmap="gray_r")
        axes[3, col].imshow(np.ma.masked_where(~edges, edges), cmap="winter", alpha=0.6, interpolation="nearest")
        axes[3, col].set_title("decoded stain after (patch grid in blue)", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "encoder_check.png", dpi=90)
    print(f"Saved {out / 'encoder_check.png'}")


if __name__ == "__main__":
    main()
