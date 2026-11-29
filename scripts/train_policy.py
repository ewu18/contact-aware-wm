"""Train the Diffusion Policies A (no history) and B (with history), oracle-relabeled.

Same data, encoder, camera noise and history features as scripts/train_world_model.py; every training
state is labeled with the oracle depth of its table. Episodes whose data-collection schedule chose
depths from tau (near_oracle) are excluded by default here too: their logged depths carry tau, and a
history policy would learn to copy them, a shortcut that does not exist at test time.

Checks on the validation tables (printed for A and B):
  loss      denoising loss on train and validation states (a much lower train value means memorization)
  1st wipe  without history: the distribution of sampled depths vs. the distribution of oracle depths
            over tables (what imitation without information can learn)
  stain 2/3 first wipe of the 2nd / 3rd stain: correlation with tau and error vs. the oracle, for one
            sample and for the mean of 16 samples

Usage:
    python scripts/train_policy.py --data data/v1 --extra-data data/onpolicy1
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env.task import oracle_depth  # noqa: E402
from learning.data import episode_schedules, frame_cache, merge_caches, split_episodes  # noqa: E402
from learning.policy import DiffusionPolicy  # noqa: E402
from learning.world_model import LatentStats  # noqa: E402
from train_world_model import Pairs, encode_all, history_index, load_encoder  # noqa: E402


def train(history: bool, pairs: Pairs, labels: torch.Tensor, train_p, args, device) -> DiffusionPolicy:
    pol = DiffusionPolicy(history=history, sees_latent=args.sees_latent).to(device)
    opt = torch.optim.AdamW(pol.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(train_p) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        pol.train()
        perm = torch.from_numpy(np.random.permutation(train_p))
        total = 0.0
        for i in range(0, len(perm), args.batch):
            p = perm[i:i + args.batch]
            b = pairs.batch(p)
            loss = pol.loss(labels[p].to(device), b["z"], b["hist"] if history else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(p)
        if epoch == 0 or (epoch + 1) % max(1, args.epochs // 5) == 0:
            print(f"  epoch {epoch + 1:>3}/{args.epochs}: loss {total / len(train_p):.4f}, "
                  f"{time.perf_counter() - t0:.0f} s")
    return pol


@torch.no_grad()
def mean_loss(pol, pairs, labels, p, device, reps=8) -> float:
    pol.eval()
    torch.manual_seed(0)
    total = 0.0
    for i in range(0, len(p), 512):
        q = torch.from_numpy(p[i:i + 512])
        b = pairs.batch(q, draw=0)
        total += sum(pol.loss(labels[q].to(device), b["z"], b["hist"] if pol.history else None).item()
                     for _ in range(reps)) / reps * len(q)
    return total / len(p)


@torch.no_grad()
def sampled(pol, pairs, p, device, n=16) -> np.ndarray:
    pol.eval()
    gen = torch.Generator(device=device).manual_seed(1)
    out = []
    for i in range(0, len(p), 256):
        b = pairs.batch(torch.from_numpy(p[i:i + 256]), draw=0)
        out.append(pol.sample(b["z"], b["hist"] if pol.history else None, n=n, generator=gen).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--extra-data", nargs="*", default=[])
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-draws", type=int, default=4)
    ap.add_argument("--sees-latent", action="store_true", help="give the policy the current latent (ablation)")
    ap.add_argument("--exclude-schedules", nargs="*", default=["near_oracle"])
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = frame_cache(args.data)
    enc, dec = load_encoder(args.encoder, device)
    train_ep, val_ep = split_episodes(int(cache["episode"].max()) + 1)
    schedules = episode_schedules(args.data)
    for extra in args.extra_data:
        cache, extra_ep = merge_caches(cache, frame_cache(extra))
        train_ep = np.concatenate([train_ep, extra_ep])
        schedules = np.concatenate([schedules, episode_schedules(extra)])
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    z_raw = torch.stack([encode_all(enc, cache["images"], device, generator=gen) for _ in range(args.noise_draws)])
    tf = torch.from_numpy(np.isin(cache["episode"], train_ep)).to(device)
    stats = LatentStats(z_raw[0, tf].mean(0), z_raw[0, tf].std(0) + 1e-6)
    pairs = Pairs(cache, stats.norm(z_raw), history_index(cache["pair_episode"]), device, dec, stats)
    labels = torch.tensor([oracle_depth(float(t)) for t in cache["pair_tau"]], dtype=torch.float32)[:, None]

    kept = np.array([e for e in train_ep if schedules[e] not in set(args.exclude_schedules)])
    train_p = np.nonzero(np.isin(cache["pair_episode"], kept))[0]
    val_p = np.nonzero(np.isin(cache["pair_episode"], val_ep))[0]
    print(f"{len(train_p)} training states from {len(kept)} episodes ({len(train_ep) - len(kept)} excluded: "
          f"{', '.join(args.exclude_schedules) or 'none'}); {len(val_p)} validation states; device: {device}")

    ep, st = cache["pair_episode"], cache["pair_stain"]
    first = np.array([p for p in val_p if p == 0 or ep[p - 1] != ep[p]])
    new_stain = np.array([p for p in val_p if p > 0 and ep[p - 1] == ep[p] and st[p - 1] != st[p]])
    oracle_val = np.array([oracle_depth(float(t)) for t in cache["pair_tau"][first]])
    for name, history in (("A", False), ("B", True)):
        print(f"Training Diffusion Policy {name} ({'with' if history else 'no'} history)")
        pol = train(history, pairs, labels, train_p, args, device)
        out = Path(args.out) / f"policy_{name}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": pol.state_dict(), "history": history, "sees_latent": args.sees_latent,
                    "mean": stats.mean.cpu(), "std": stats.std.cpu(), "encoder": args.encoder,
                    "val_episodes": val_ep}, out / "policy.pt")
        print(f"  denoising loss: train {mean_loss(pol, pairs, labels, train_p[:5000], device):.4f}, "
              f"validation {mean_loss(pol, pairs, labels, val_p, device):.4f}")
        s1 = sampled(pol, pairs, first, device)
        q = [10, 50, 90]
        print(f"  first wipe (no history), depth percentiles 10/50/90: samples "
              f"{' / '.join(f'{100 * v:.2f}' for v in np.percentile(s1, q))} cm; oracle depths over tables "
              f"{' / '.join(f'{100 * v:.2f}' for v in np.percentile(oracle_val, q))} cm; mean of 16 samples "
              f"{100 * s1.mean(1).mean():.2f} +- {100 * s1.mean(1).std():.2f} cm")
        if len(new_stain):
            s2 = sampled(pol, pairs, new_stain, device)
            taus = cache["pair_tau"][new_stain]
            orc = np.array([oracle_depth(float(t)) for t in taus])
            for label, d in (("one sample", s2[:, 0]), ("mean of 16", s2.mean(1))):
                corr = np.corrcoef(d, taus)[0, 1] if d.std() > 0 else 0.0
                print(f"  stain 2/3 first wipe, {label:<10}: corr(depth, tau) {corr:.3f}, MAE vs oracle "
                      f"{100 * np.abs(d - orc).mean():.2f} cm, share below oracle - 0.1 cm {np.mean(d < orc - 0.001):.2f}")


if __name__ == "__main__":
    main()
