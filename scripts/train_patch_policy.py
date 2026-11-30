"""Train the spatial Diffusion Policies A (no history) and B (with the spatial memory), and check them offline.

Same data, frozen encoder, camera noise, split and history tensors as scripts/train_patch_world_model.py.
Every training state (the image before a logged wipe, with the logged earlier wipes as history) is
labelled with the action of the oracle that knows the tau map (oracle_J in the dataset). near_oracle
episodes are excluded: their logged actions carry tau, and a history policy would learn to copy them,
a shortcut that does not exist at test time.

Offline checks on validation tables (training schedules only):
  1. Denoising loss on training and validation states (a much lower training value = memorized tables).
  2. The policy's action against the oracle's, in the format of the world models' planning check:
     agreement on which patches to wipe, and the depth difference on the patches both wipe, for one
     sample ("sample") and for the per-patch median of 8 samples ("median").
     Expected: without history both policies can only guess the depth; with history B follows the oracle.

Usage:
    python scripts/train_patch_policy.py                         # data/patch_v1, runs/patch_encoder
    python scripts/train_patch_policy.py --data data/patch_dev --epochs 2 --check-states 40
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.patch_task import safe_depths  # noqa: E402
from learning.patch_data import patch_frame_cache  # noqa: E402
from learning.patch_policy import PatchDiffusionPolicy, decide  # noqa: E402
from learning.patch_world_model import load_patch_encoder  # noqa: E402
from train_patch_world_model import (KIND_NAMES, PatchPairs, encode_dataset, saved_stats, split_pairs,  # noqa: E402
                                     wipe_kinds)

SPECS = {"A": False, "B": True}      # policy name -> uses the history


def train(name: str, pairs: PatchPairs, labels: torch.Tensor, train_p: np.ndarray, args, device, n_patches: int):
    policy = PatchDiffusionPolicy(history=SPECS[name], n_patches=n_patches).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train_p) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1))
    rng = np.random.default_rng(args.seed + 10 + int(SPECS[name]))
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        policy.train()
        perm, total = rng.permutation(train_p), 0.0
        n_batches = len(perm) // args.batch
        for i in range(n_batches):
            p = perm[i * args.batch:(i + 1) * args.batch]
            b = pairs.batch(p)
            loss = policy.loss(labels[p].to(device), b["z"], pairs.layout, b["hist"] if policy.history else None)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % 2 == 0 or epoch == args.epochs - 1:
            print(f"  [{name}] epoch {epoch + 1:>3}/{args.epochs}: denoising loss {total / max(n_batches, 1):.4f}, "
                  f"{time.perf_counter() - t0:.0f} s")
    return policy.eval()


@torch.no_grad()
def denoising_loss(policy, pairs: PatchPairs, labels: torch.Tensor, idx: np.ndarray, device, repeats: int = 4) -> float:
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(0)
    total, count = 0.0, 0
    for _ in range(repeats):
        for i in range(0, len(idx), 256):
            p = idx[i:i + 256]
            b = pairs.batch(p, draw=0)
            total += policy.loss(labels[p].to(device), b["z"], pairs.layout, b["hist"] if policy.history else None).item() * len(p)
            count += len(p)
    torch.random.set_rng_state(gen_state)
    return total / max(count, 1)


@torch.no_grad()
def policy_actions(policy, pairs: PatchPairs, idx: np.ndarray, n: int = 8, batch: int = 64) -> dict:
    """The policy's action for the state before each wipe in idx: {"sample": (N, K), "median": (N, K)}."""
    d_max = float(safe_depths()[-1])
    out = {"sample": [], "median": []}
    for i in range(0, len(idx), batch):
        b = pairs.batch(idx[i:i + batch], draw=0)
        samples = policy.sample(b["z"], pairs.layout, b["hist"] if policy.history else None, n=n).clamp(max=d_max)
        for mode in out:
            out[mode].append(decide(samples, mode).cpu().numpy())
    return {mode: np.concatenate(v) for mode, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/patch_v1")
    ap.add_argument("--encoder", default="runs/patch_encoder/encoder.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--noise-draws", type=int, default=2)
    ap.add_argument("--exclude-schedules", default="near_oracle", help="comma-separated; '' trains on everything")
    ap.add_argument("--check-states", type=int, default=600, help="validation states for the action check")
    ap.add_argument("--models", nargs="+", default=list(SPECS), choices=list(SPECS))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = patch_frame_cache(args.data)
    enc, dec = load_patch_encoder(args.encoder, device)
    n_patches = int(cache["patch_grid"][0]) * int(cache["patch_grid"][1])
    excluded = [s for s in args.exclude_schedules.split(",") if s]
    train_p, val_p, train_ep, val_ep = split_pairs(cache, args.seed, excluded)
    val_p = val_p[~np.isin(cache["episode_schedule"][cache["pair_episode"][val_p]], excluded)]
    labels = torch.from_numpy(cache["pair_oracle_J"])
    print(f"training on {len(train_p)} wipes (excluded schedules: {excluded or 'none'}), validating on {len(val_p)} wipes "
          f"of unseen tables; labels: oracle_J; device: {device}")

    t0 = time.perf_counter()
    # all spatial models share the latent statistics of the first training run
    z, stats = encode_dataset(cache, enc, device, args.seed, args.noise_draws, train_ep, saved_stats(args.out, device))
    print(f"encoded {z.shape[1]} frames under {z.shape[0]} noise draw(s) in {time.perf_counter() - t0:.0f} s")
    pairs = PatchPairs(cache, z, device, dec, stats)
    kind, _ = wipe_kinds(cache)

    policies = {}
    for name in args.models:
        print(f"\nTraining Diffusion Policy {name} ({'with' if SPECS[name] else 'without'} history)")
        policies[name] = train(name, pairs, labels, train_p, args, device, n_patches)
        out = Path(args.out) / f"patch_policy_{name}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": policies[name].state_dict(), "history": SPECS[name],
                    "latent_mean": stats.mean.flatten().cpu(), "latent_std": stats.std.flatten().cpu(),
                    "patch_image": cache["patch_image"], "patch_grid": cache["patch_grid"], "args": vars(args)},
                   out / "policy.pt")

    rng = np.random.default_rng(args.seed)
    train_sample = np.sort(rng.choice(train_p, size=min(len(train_p), len(val_p)), replace=False))
    print("\nCheck 1: denoising loss (training tables / validation tables)")
    for name, policy in policies.items():
        print(f"  {name}: {denoising_loss(policy, pairs, labels, train_sample, device):.4f} / "
              f"{denoising_loss(policy, pairs, labels, val_p, device):.4f}")

    idx = np.sort(rng.choice(val_p, size=min(args.check_states, len(val_p)), replace=False))
    oracle = cache["pair_oracle_J"][idx]
    actions = {name: policy_actions(policy, pairs, idx) for name, policy in policies.items()}
    print(f"\nCheck 2: policy vs. the oracle that knows the tau map, on {len(idx)} validation states")
    print("  per entry: share of patches with the oracle's wipe/skip choice, then mean and mean absolute depth "
          "difference (cm) on the patches both wipe")
    for k, kn in list(enumerate(KIND_NAMES)) + [(None, "all")]:
        sel = np.ones(len(idx), dtype=bool) if k is None else kind[idx] == k
        if not sel.any():
            continue
        row = f"  {kn:<38} {sel.sum():>5}  "
        for name in policies:
            for mode in ("sample", "median"):
                a, o = actions[name][mode][sel], oracle[sel]
                both = (a > 0) & (o > 0)
                diff = 100 * (a[both] - o[both]) if both.any() else np.zeros(1)
                row += f"  {name} {mode}: {np.mean((a > 0) == (o > 0)):.3f}, {diff.mean():+.2f}, {np.abs(diff).mean():.2f}"
        print(row)
    print(f"\nSaved {', '.join(str(Path(args.out) / f'patch_policy_{n}' / 'policy.pt') for n in policies)}")


if __name__ == "__main__":
    main()
