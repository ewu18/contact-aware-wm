"""Train P, a RGB-to-RGB dynamics baseline for the spatial latent model D.

Uses D's data split, latent normalization, action-outcome history, frozen stain reader,
and planner. The only changed prediction target is the next RGB frame instead of the
next latent map. Near-oracle episodes are excluded from dynamics training as in D.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning.patch_data import patch_frame_cache
from learning.patch_models import read_mask
from learning.patch_pixel_world_model import PixelWorldModel, predicted_pixel_mask
from learning.patch_world_model import LatentMapStats, action_planes, load_patch_encoder, patch_onehot
from scripts.train_patch_world_model import (PatchPairs, encode_dataset, split_pairs,
                                             wipe_kinds, KIND_NAMES)


def rgb_batch(images, draw, indices, device):
    x = torch.from_numpy(images[np.asarray(draw), np.asarray(indices)]).to(device)
    return x.permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def offline_errors(wm, pairs, noisy_images, indices, enc, dec, onehot, pixel_layout, device, batch=16):
    errors, baseline = [], []
    for i in range(0, len(indices), batch):
        p = torch.as_tensor(indices[i:i + batch])
        b = pairs.batch(p, draw=0)
        before = rgb_batch(noisy_images, b["draw"], pairs.pb[p], device)
        ap = action_planes(pairs.action[p].to(device), pixel_layout)
        pred = read_mask(predicted_pixel_mask(wm, enc, dec, before, ap, wm.encode_memory(b["hist"])))
        pred_sum = torch.einsum("bhw,khw->bk", pred, onehot)
        after_sum = torch.einsum("bhw,khw->bk", b["mask_after"], onehot)
        before_sum = torch.einsum("bhw,khw->bk", b["mask_before"], onehot)
        total = before_sum.sum(1).clamp(min=1e-6)
        errors.extend(((pred_sum - after_sum).abs().sum(1) / total).cpu().tolist())
        baseline.extend(((before_sum - after_sum).abs().sum(1) / total).cpu().tolist())
    return np.asarray(errors), np.asarray(baseline)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/patch_v1")
    ap.add_argument("--encoder", default="runs/patch_encoder/encoder.pt")
    ap.add_argument("--latent-wm", default="runs/patch_wm_D/wm.pt",
                    help="fresh D checkpoint supplying the identical latent normalization")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise-draws", type=int, default=2)
    ap.add_argument("--out", default="runs/patch_pixel_wm_P")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = patch_frame_cache(args.data)
    enc, dec = load_patch_encoder(args.encoder, device)
    train_p, val_p, train_ep, _ = split_pairs(cache, args.seed, ["near_oracle"])
    latent_ck = torch.load(args.latent_wm, map_location=device, weights_only=False)
    if not np.array_equal(latent_ck["patch_image"], cache["patch_image"]):
        raise ValueError("The D checkpoint and dataset have different patch layouts.")
    stats = LatentMapStats(latent_ck["latent_mean"].to(device), latent_ck["latent_std"].to(device))
    z, stats, noisy_images = encode_dataset(cache, enc, device, args.seed,
                                            1 if args.eval_only else args.noise_draws,
                                            train_ep, stats, return_noisy=True)
    pairs = PatchPairs(cache, z, device, dec, stats)
    grid = tuple(int(v) for v in cache["patch_grid"])
    pixel_layout = torch.from_numpy(cache["patch_image"].astype(np.int64)).to(device)
    onehot = torch.from_numpy(patch_onehot(cache["patch_image"], grid[0] * grid[1])).to(device)
    wm = PixelWorldModel(history=True).to(device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"P RGB dynamics: {len(train_p)} training wipes, {len(val_p)} validation wipes; {len(cache['images'])} frames; device {device}", flush=True)
    if args.eval_only:
        ck = torch.load(out / "wm.pt", map_location=device, weights_only=False)
        wm.load_state_dict(ck["model"])
    else:
        opt = torch.optim.AdamW(wm.parameters(), lr=args.lr, weight_decay=1e-4)
        n_batches = len(train_p) // args.batch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                   total_steps=max(args.epochs * n_batches, 1))
        rng = np.random.default_rng(args.seed + 1)  # D uses this shuffle seed
        t0 = time.perf_counter()
        for epoch in range(args.epochs):
            wm.train()
            perm = rng.permutation(train_p)
            total = np.zeros(2)
            for i in range(n_batches):
                p = torch.as_tensor(perm[i * args.batch:(i + 1) * args.batch])
                b = pairs.batch(p)
                x = rgb_batch(noisy_images, b["draw"], pairs.pb[p], device)
                y = rgb_batch(noisy_images, b["draw"], pairs.pa[p], device)
                ap = action_planes(pairs.action[p].to(device), pixel_layout)
                next_rgb = wm(x, ap, wm.encode_memory(b["hist"]))
                z_next = enc.net(next_rgb * 2.0 - 1.0)[:, :, :32, :32]
                mask_loss = F.binary_cross_entropy_with_logits(dec(z_next), b["mask_after"])
                rgb_loss = F.mse_loss(next_rgb, y)
                loss = mask_loss + rgb_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
                opt.step()
                sched.step()
                total += [mask_loss.item(), rgb_loss.item()]
            print(f"P epoch {epoch + 1}/{args.epochs}: mask BCE {total[0]/n_batches:.4f}, RGB MSE {total[1]/n_batches:.4f}, "
                  f"elapsed {(time.perf_counter()-t0)/60:.1f} min", flush=True)
        torch.save({"model": wm.eval().state_dict(), "history": "image", "latent_mean": stats.mean.flatten().cpu(),
                    "latent_std": stats.std.flatten().cpu(), "patch_image": cache["patch_image"],
                    "patch_grid": cache["patch_grid"], "args": vars(args)}, out / "wm.pt")
    wm.eval()
    pair_ep = cache["pair_episode"]
    val_same = val_p[cache["episode_schedule"][pair_ep[val_p]] != "near_oracle"]
    kinds, _ = wipe_kinds(cache)
    errors, baseline = offline_errors(wm, pairs, noisy_images, val_same, enc, dec,
                                      onehot, pixel_layout, device)
    summary = {"validation_wipes": int(len(val_same)), "training_wipes": int(len(train_p)),
               "pixel_parameters": sum(p.numel() for p in wm.parameters()),
               "groups": {}}
    for k, label in list(enumerate(KIND_NAMES)) + [(None, "all")]:
        sel = np.ones(len(val_same), dtype=bool) if k is None else kinds[val_same] == k
        if sel.any():
            summary["groups"][label] = {"n": int(sel.sum()), "pixel_error": float(errors[sel].mean()),
                                        "no_change_error": float(baseline[sel].mean())}
            print(f"{label}: n={sel.sum()}, pixel error={errors[sel].mean():.4f}, no-change={baseline[sel].mean():.4f}", flush=True)
    (out / "offline_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"{'Loaded' if args.eval_only else 'Saved'} {out / 'wm.pt'}; "
          f"saved {out / 'offline_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
