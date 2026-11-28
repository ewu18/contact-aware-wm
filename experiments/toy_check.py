"""Toy (non-image) check of the 2 x 2 design before building image models.

The toy replaces the MuJoCo environment by its measured scalar response (step 8):
    mean force     F(d) = SLIDE_STIFFNESS * d + SLIDE_OFFSET              (N)
    removal        r = sigmoid((F(d) - tau) / w) + observation noise
    state          s = remaining fraction of the current stain, s' = s * (1 - r)
"Appearance" is s: like the image, it says how much stain is left but nothing about tau.

Episodes follow the real task (env/task.py): one table (one tau), N_STAINS stains one after another,
at most MAX_WIPES_PER_STAIN wipes per stain, a stain is done once less than CLEAN_THRESHOLD is left.
The history carries over between stains. Same tau range, depth schedules and cost as the real task.

Settings:
    A  policy, no history         s -> d                  behavior cloning on oracle-relabeled actions
    B  policy, with history       (s, h) -> d             same, plus the history
    C  world model, no history    (s, d) -> r, planner    trained on logged transitions
    D  world model, with history  (s, h, d) -> r, planner
    E  oracle (knows tau)         F  world model given the true tau, planner
    I  Bayes-optimal: true toy model, posterior over tau from the history, greedy planner.
       The best possible decision without knowing tau; the yardstick for B and D.
    G  probe-and-deepen rule      H  fixed deep wipe
The history encoder is a permutation-invariant set encoder over past (d, r) pairs. In the toy the
policy regresses the oracle depth (MSE) instead of using a diffusion model.

Usage:
    python experiments/toy_check.py            # CPU is fine; a few minutes
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.dataset import SCHEDULE_PROBS, sample_depths  # noqa: E402
from env.task import (CLEAN_THRESHOLD, DEPTH_RANGE, F_MAX, LAMBDA_FORCE, MAX_WIPES_PER_STAIN,  # noqa: E402
                      N_STAINS, TAU_RANGE, episode_score)

SLIDE_STIFFNESS, SLIDE_OFFSET = 726.5, 0.19   # N/m, N (fit to scripts/check_env.py)
PEAK_MARGIN = 0.75     # N, 0.5 s peak force minus pass-averaged force
WIDTH = 1.0            # N, removal sigmoid width
OBS_NOISE = 0.01       # std of the observed removal fraction
HMAX = N_STAINS * MAX_WIPES_PER_STAIN                          # longest possible history
D_GRID = np.round(np.arange(0.0, DEPTH_RANGE[1] + 1e-9, 0.0005), 4)   # planner candidates (m)
TAU_GRID = np.linspace(*TAU_RANGE, 241)                         # for the Bayes-optimal reference
OUT = Path("outputs/toy")
torch.manual_seed(0)


# ----- toy simulator and cost -----
def force(d):
    return SLIDE_STIFFNESS * np.asarray(d) + SLIDE_OFFSET


def removal(d, tau):
    return 1.0 / (1.0 + np.exp(-(force(d) - tau) / WIDTH))


def unsafe(d):
    return force(d) + PEAK_MARGIN > F_MAX


def wipe_objective(r, d):
    """Per-wipe J used for decisions: fraction of the current stain removed minus the force cost."""
    return r - LAMBDA_FORCE * force(d)


def best_depth(expected_r):
    """Planner: depth on the grid maximizing J, excluding unsafe depths and d = 0."""
    J = wipe_objective(expected_r, D_GRID)
    J[unsafe(D_GRID) | (D_GRID == 0)] = -np.inf
    return float(D_GRID[int(np.argmax(J))])


def oracle_depth_toy(tau):
    return best_depth(removal(D_GRID, tau))


def bayes_depth(past):
    logp = np.zeros_like(TAU_GRID)
    for d, r in past:
        logp += -0.5 * ((r - removal(d, TAU_GRID)) / OBS_NOISE) ** 2
    p = np.exp(logp - logp.max())
    p /= p.sum()
    return best_depth((p[None, :] * removal(D_GRID[:, None], TAU_GRID[None, :])).sum(1))


def play(tau, choose, rng):
    """One episode. choose(s, past) -> depth. Returns per-stain cleaned fractions, total force, unsafe count,
    and the logged wipes (s, d, r_observed, past)."""
    past, cleaned, total_force, n_unsafe, log = [], [], 0.0, 0, []
    for _ in range(N_STAINS):
        s = 1.0
        for _ in range(MAX_WIPES_PER_STAIN):
            if s < CLEAN_THRESHOLD:
                break
            d = choose(s, past)
            r = float(removal(d, tau))
            r_obs = float(np.clip(r + rng.normal(0, OBS_NOISE), 0, 1))
            log.append((s, d, r_obs, list(past)))
            total_force += float(force(d))
            n_unsafe += int(unsafe(d))
            s *= 1 - r
            past.append((d, r_obs))
        cleaned.append(1 - s)
    return cleaned, total_force, n_unsafe, log


def collect(n_episodes: int, rng: np.random.Generator) -> list[dict]:
    """Logged episodes with the data-collection schedules (depths consumed in order across stains)."""
    episodes = []
    names, probs = list(SCHEDULE_PROBS), list(SCHEDULE_PROBS.values())
    for _ in range(n_episodes):
        tau = rng.uniform(*TAU_RANGE)
        depths = iter(sample_depths(rng.choice(names, p=probs), tau, HMAX, rng))
        _, _, _, log = play(tau, lambda s, past: next(depths), rng)
        episodes.append({"tau": tau, "log": log})
    return episodes


# ----- features -----
def hist_tensor(past):
    h = np.zeros((HMAX, 2), dtype=np.float32)
    m = np.zeros(HMAX, dtype=np.float32)
    for k, (d, r) in enumerate(past[-HMAX:]):
        h[k] = (100 * d, r)
        m[k] = 1.0
    return h, m


def build_samples(episodes):
    S, H, M, D, R, T, Y = [], [], [], [], [], [], []
    for ep in episodes:
        y = 100 * oracle_depth_toy(ep["tau"])          # oracle relabel for the policies
        for s, d, r, past in ep["log"]:
            h, m = hist_tensor(past)
            S.append(s), H.append(h), M.append(m), D.append(100 * d), R.append(r), T.append(ep["tau"]), Y.append(y)
    f = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return {"s": f(S)[:, None], "h": f(H), "m": f(M), "d": f(D)[:, None], "r": f(R)[:, None],
            "tau": f(T)[:, None] / 10.0, "y": f(Y)[:, None]}


# ----- models -----
def mlp(n_in, n_out, width=64):
    return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, n_out))


class HistoryEncoder(nn.Module):
    """Mean of per-wipe embeddings of (d, r), plus the number of past wipes."""
    def __init__(self, dim=32):
        super().__init__()
        self.phi = mlp(2, dim)
        self.dim = dim + 1

    def forward(self, h, m):
        e = self.phi(h) * m[..., None]
        n = m.sum(1, keepdim=True)
        return torch.cat([e.sum(1) / n.clamp(min=1), n / HMAX], dim=1)


class Model(nn.Module):
    """kind: 'policy' (outputs depth in cm) or 'wm' (outputs the removal logit for a given depth)."""
    def __init__(self, kind: str, history: bool, give_tau: bool = False):
        super().__init__()
        self.kind, self.history, self.give_tau = kind, history, give_tau
        self.henc = HistoryEncoder() if history else None
        n_in = 1 + (self.henc.dim if history else 0) + (1 if give_tau else 0) + (1 if kind == "wm" else 0)
        self.head = mlp(n_in, 1)

    def forward(self, b, d=None):
        x = [b["s"]]
        if self.history:
            x.append(self.henc(b["h"], b["m"]))
        if self.give_tau:
            x.append(b["tau"])
        if self.kind == "wm":
            x.append(d / 3.0)
        return self.head(torch.cat(x, dim=1))


def train(model: Model, data: dict, epochs=150, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = data["s"].shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = {k: v[perm[i:i + 512]] for k, v in data.items()}
            if model.kind == "policy":
                loss = ((model(b) - b["y"]) ** 2).mean()
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(model(b, b["d"]), b["r"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ----- deciders -----
def make_chooser(name, models, tau):
    @torch.no_grad()
    def choose(s, past):
        if name == "E oracle":
            return oracle_depth_toy(tau)
        if name == "I Bayes-optimal":
            return bayes_depth(past)
        if name == "G probe-deepen":
            if not past:
                return 0.010
            d_prev, r_prev = past[-1]
            return float(np.clip(d_prev + (0.0 if r_prev > 0.9 else 0.005), *DEPTH_RANGE))
        if name == "H fixed deep":
            return float(D_GRID[~unsafe(D_GRID)].max())
        model = models[name]
        h, m = hist_tensor(past)
        t = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
        b = {"s": t([[s]]), "h": t(h)[None], "m": t(m)[None], "tau": t([[tau / 10.0]])}
        if model.kind == "policy":
            return float(np.clip(model(b).item() / 100.0, DEPTH_RANGE[0] + 1e-4, DEPTH_RANGE[1]))
        n = len(D_GRID)
        bb = {k: v.expand(n, *v.shape[1:]) for k, v in b.items()}
        r_hat = torch.sigmoid(model(bb, t(100 * D_GRID)[:, None])).numpy()[:, 0]
        return best_depth(r_hat)
    return choose


def main() -> None:
    rng = np.random.default_rng(0)
    data = build_samples(collect(2000, rng))
    print(f"Toy data: 2000 episodes ({N_STAINS} stains each), {data['s'].shape[0]} wipes")
    models = {
        "A policy": train(Model("policy", history=False), data),
        "B policy + h": train(Model("policy", history=True), data),
        "C WM": train(Model("wm", history=False), data),
        "D WM + h": train(Model("wm", history=True), data),
        "F WM + tau": train(Model("wm", history=False, give_tau=True), data),
    }
    names = ["A policy", "B policy + h", "C WM", "D WM + h", "I Bayes-optimal", "E oracle", "F WM + tau",
             "G probe-deepen", "H fixed deep"]

    test_taus = np.random.default_rng(1).uniform(*TAU_RANGE, 300)
    print(f"\nEpisodes on {len(test_taus)} test tables: {N_STAINS} stains each, <= {MAX_WIPES_PER_STAIN} wipes per stain")
    print(f"{'setting':<16} {'cleaned/stain':>13} {'wipes':>6} {'total force':>12} {'unsafe':>7} {'score':>7}")
    for name in names:
        res = []
        for tau in test_taus:
            cleaned, total_force, n_unsafe, log = play(tau, make_chooser(name, models, tau), np.random.default_rng(2))
            res.append((np.mean(cleaned), len(log), total_force, n_unsafe / max(len(log), 1),
                        episode_score(cleaned, total_force)))
        res = np.array(res).mean(0)
        print(f"{name:<16} {res[0]:>13.3f} {res[1]:>6.2f} {res[2]:>10.1f} N {res[3]:>7.3f} {res[4]:>7.3f}")
    print(f"(score = sum of cleaned fractions over the {N_STAINS} stains - {LAMBDA_FORCE} * total force; "
          f"max possible = {N_STAINS})")

    # Key experiment 1: same image, same first wipe d1 = 1 cm that leaves table B unchanged.
    taus_b = np.arange(10.0, 16.01, 1.0)
    shown = ["A policy", "B policy + h", "C WM", "D WM + h", "I Bayes-optimal", "E oracle"]
    d1 = 0.010
    key1 = {n: [make_chooser(n, models, tb)(1.0 - float(removal(d1, tb)), [(d1, float(removal(d1, tb)))])
                for tb in taus_b] for n in shown}
    print("\nKey experiment 1: first wipe d1 = 1.0 cm leaves table B unchanged (tau_B >= 10 N); second depth d2 (cm)")
    print(f"{'setting':<16} | " + " ".join(f"{f'{t:.0f} N':>6}" for t in taus_b))
    for n in shown:
        print(f"{n:<16} | " + " ".join(f"{100 * x:>6.2f}" for x in key1[n]))

    # Key experiment 2: carry-over. Each setting plays the first stain itself; what depth does it use for
    # its FIRST wipe on the SECOND stain of the same table?
    taus_c = np.arange(4.0, 16.01, 2.0)
    key2 = {}
    for n in shown:
        row = []
        for tau in taus_c:
            _, _, _, log = play(tau, make_chooser(n, models, tau), np.random.default_rng(3))
            firsts = [d for k, (s, d, r, past) in enumerate(log) if s == 1.0 and k > 0]
            row.append(firsts[0] if firsts else np.nan)
        key2[n] = row
    print("\nKey experiment 2: first depth on the SECOND stain of the same table (cm) vs. tau")
    print(f"{'setting':<16} | " + " ".join(f"{f'{t:.0f} N':>6}" for t in taus_c))
    for n in shown:
        print(f"{n:<16} | " + " ".join(f"{100 * x:>6.2f}" for x in key2[n]))

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        styles = {"A policy": "s--", "B policy + h": "s-", "C WM": "o--", "D WM + h": "o-",
                  "I Bayes-optimal": "k:", "E oracle": "k-"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for n, st in styles.items():
            axes[0].plot(taus_b, 100 * np.array(key1[n]), st, label=n, alpha=0.5 if n == "E oracle" else 1)
            axes[1].plot(taus_c, 100 * np.array(key2[n]), st, label=n, alpha=0.5 if n == "E oracle" else 1)
        axes[0].set(xlabel="tau of table B (N)", ylabel="second depth d2 (cm)",
                    title="1: first wipe (1 cm) left table B unchanged")
        axes[1].set(xlabel="tau (N)", ylabel="first depth on the second stain (cm)",
                    title="2: carry-over to the next stain")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "key_experiments.png", dpi=110)
        print(f"\nSaved {OUT / 'key_experiments.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
