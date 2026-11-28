"""Toy (non-image) check of the 2 x 2 design before building image models.

The toy replaces the MuJoCo environment by its measured scalar response (step 8):
    mean force     F(d) = SLIDE_STIFFNESS * d + SLIDE_OFFSET              (N)
    removal        r = sigmoid((F(d) - tau) / w) + observation noise
    state          s = remaining stain fraction, s' = s * (1 - r)
"Appearance" is the remaining fraction s: like the image, it says how much stain is left but nothing
about tau. Episodes use the same tau range, the same data-collection schedules, and the same cost
objective J = r - LAMBDA_FORCE * F per wipe (r = fraction of the current stain removed). All settings
share one stopping rule: once less than CLEAN (10 %) of the initial stain is left, which is visible in
the image, the robot stops wiping (depth 0, no force).

Models (small MLPs; the history encoder is a permutation-invariant set encoder over past (d, r) pairs):
    A  policy, no history         s -> d                  behavior cloning on oracle-relabeled actions
    B  policy, with history       (s, h) -> d             same, plus the history
    C  world model, no history    (s, d) -> r, planner    trained on logged transitions
    D  world model, with history  (s, h, d) -> r, planner
Reference points: E oracle (knows tau), F world model given the true tau, G probe-and-deepen rule,
H fixed deep wipe.

Expected outcome if the design works:
  - in the key experiment (same first wipe, same appearance, different tau), A and C give the same
    second depth for both tables, while B and D follow the oracle;
  - B and D beat A and C on the episode metrics (memory effect);
  - F is close to E (the world model and planner are good when tau is known).

Usage:
    python experiments/toy_check.py            # CPU is fine; about a minute
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.dataset import SCHEDULE_PROBS, sample_depths  # noqa: E402
from env.task import CLEAN_THRESHOLD, DEPTH_RANGE, F_MAX, LAMBDA_FORCE, TAU_RANGE  # noqa: E402

SLIDE_STIFFNESS, SLIDE_OFFSET = 726.5, 0.19   # N/m, N (fit to scripts/check_env.py)
PEAK_MARGIN = 0.75     # N, 0.5 s peak force minus pass-averaged force
WIDTH = 1.0            # N, removal sigmoid width
OBS_NOISE = 0.01       # std of the observed removal fraction
K = 4                  # wipes per episode
D_GRID = np.round(np.arange(0.0, DEPTH_RANGE[1] + 1e-9, 0.0005), 4)   # planner candidates (m)
OUT = Path("outputs/toy")
torch.manual_seed(0)


# ----- toy simulator -----
def force(d):
    return SLIDE_STIFFNESS * np.asarray(d) + SLIDE_OFFSET


def removal(d, tau):
    return 1.0 / (1.0 + np.exp(-(force(d) - tau) / WIDTH))


def wipe_force(d):
    """Mean force of a wipe at depth d; d = 0 means "do not wipe" and costs nothing."""
    return np.where(np.asarray(d) > 0, force(d), 0.0)


CLEAN = CLEAN_THRESHOLD   # stop once less than 10 % of the initial stain is left


def objective(r, d):
    """J for one wipe: fraction of the current stain removed minus the force cost (env/task.py)."""
    return r - LAMBDA_FORCE * wipe_force(d)


def oracle_depth_toy(tau):
    """The oracle knows tau: best depth on the grid for the true J (about the 95 % depth)."""
    J = objective(removal(D_GRID, tau), D_GRID)
    J[unsafe(D_GRID) | (D_GRID == 0)] = -np.inf
    return float(D_GRID[int(np.argmax(J))])


def unsafe(d):
    return force(d) + PEAK_MARGIN > F_MAX


def collect(n_episodes: int, rng: np.random.Generator) -> list[dict]:
    """Logged episodes with the same depth schedules as scripts/generate_dataset.py."""
    episodes = []
    names, probs = list(SCHEDULE_PROBS), list(SCHEDULE_PROBS.values())
    for _ in range(n_episodes):
        tau = rng.uniform(*TAU_RANGE)
        depths = sample_depths(rng.choice(names, p=probs), tau, K, rng)
        s, rows = 1.0, []
        for d in depths:
            r = removal(d, tau)
            r_obs = float(np.clip(r + rng.normal(0, OBS_NOISE), 0, 1))
            rows.append((s, d, r_obs))
            s = s * (1 - r)
        episodes.append({"tau": tau, "rows": rows})
    return episodes


# ----- features -----
def hist_tensor(past: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Past (d in cm, r) pairs padded to K - 1, plus a mask."""
    h = np.zeros((K - 1, 2), dtype=np.float32)
    m = np.zeros(K - 1, dtype=np.float32)
    for k, (d, r) in enumerate(past[-(K - 1):]):
        h[k] = (100 * d, r)
        m[k] = 1.0
    return h, m


def build_samples(episodes):
    """One sample per logged wipe: (s, history, d, r, tau, oracle label)."""
    S, H, M, D, R, T, Y = [], [], [], [], [], [], []
    for ep in episodes:
        past = []
        for s, d, r in ep["rows"]:
            h, m = hist_tensor(past)
            S.append(s), H.append(h), M.append(m), D.append(100 * d), R.append(r), T.append(ep["tau"])
            Y.append(100 * oracle_depth_toy(ep["tau"]))   # oracle relabel
            past.append((d, r))
    f = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return {"s": f(S)[:, None], "h": f(H), "m": f(M), "d": f(D)[:, None], "r": f(R)[:, None],
            "tau": f(T)[:, None] / 10.0, "y": f(Y)[:, None]}


# ----- models -----
def mlp(n_in, n_out, width=64):
    return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, n_out))


class HistoryEncoder(nn.Module):
    """Mean of per-step embeddings of (d, r), plus the number of past wipes."""
    def __init__(self, dim=32):
        super().__init__()
        self.phi = mlp(2, dim)
        self.dim = dim + 1

    def forward(self, h, m):
        e = self.phi(h) * m[..., None]
        n = m.sum(1, keepdim=True)
        return torch.cat([e.sum(1) / n.clamp(min=1), n / (K - 1)], dim=1)


class Model(nn.Module):
    """kind: 'policy' (outputs depth in cm) or 'wm' (outputs removal logit for a given depth)."""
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


def train(model: Model, data: dict, epochs=300, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = data["s"].shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            b = {k: v[idx] for k, v in data.items()}
            if model.kind == "policy":
                loss = ((model(b) - b["y"]) ** 2).mean()                       # behavior cloning (oracle labels)
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(model(b, b["d"]), b["r"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ----- deciders -----
def batch_of(s, past, tau):
    h, m = hist_tensor(past)
    t = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return {"s": t([[s]]), "h": t(h)[None], "m": t(m)[None], "tau": t([[tau / 10.0]])}


@torch.no_grad()
def decide(name, models, s, past, tau):
    """Depth (m) chosen by each setting, given state, history, and (only for E, F) the true tau."""
    if s < CLEAN:
        return 0.0  # shared stopping rule: the table looks clean
    if name == "E oracle":
        return oracle_depth_toy(tau)
    if name == "G probe-deepen":
        if not past:
            return 0.010
        d_prev, r_prev = past[-1]
        return float(np.clip(d_prev + (0.0 if r_prev > 0.9 else 0.005), *DEPTH_RANGE))
    if name == "H fixed deep":
        return float(D_GRID[~unsafe(D_GRID)].max())
    model = models[name]
    b = batch_of(s, past, tau)
    if model.kind == "policy":
        return float(np.clip(model(b).item() / 100.0, *DEPTH_RANGE))
    # Planner: expected J over the depth grid, predicted-unsafe depths excluded.
    n = len(D_GRID)
    bb = {k: v.expand(n, *v.shape[1:]) for k, v in b.items()}
    r_hat = torch.sigmoid(model(bb, torch.tensor(100 * D_GRID, dtype=torch.float32)[:, None])).numpy()[:, 0]
    J = objective(r_hat, D_GRID)
    J[D_GRID == 0] = -np.inf
    J[unsafe(D_GRID)] = -np.inf
    return float(D_GRID[int(np.argmax(J))])


def run_episode(name, models, tau, rng):
    s, past, total_force, total_J, n_clean, n_unsafe = 1.0, [], 0.0, 0.0, K + 1, 0
    for k in range(K):
        d = decide(name, models, s, past, tau)
        r = float(removal(d, tau)) if d > 0 else 0.0
        total_force += float(wipe_force(d))
        total_J += float(objective(r, d)) if d > 0 else 0.0
        n_unsafe += int(unsafe(d))
        s *= 1 - r
        if d > 0:  # a skipped wipe adds nothing to the history
            past.append((d, float(np.clip(r + rng.normal(0, OBS_NOISE), 0, 1))))
        if s < CLEAN and n_clean > K:
            n_clean = k + 1
    return s, n_clean, total_force, total_J, n_unsafe


def evaluate(name, models, taus, rng):
    out = {"left": [], "wipes_to_clean": [], "excess_force": [], "unsafe": [], "J": []}
    for tau in taus:
        s, n_clean, total_force, total_J, n_unsafe = run_episode(name, models, tau, rng)
        oracle_force = run_episode("E oracle", models, tau, np.random.default_rng(0))[2]
        out["left"].append(s)
        out["wipes_to_clean"].append(n_clean)
        out["excess_force"].append(total_force - oracle_force)
        out["unsafe"].append(n_unsafe / K)
        out["J"].append(total_J)
    return {k: float(np.mean(v)) for k, v in out.items()}


@torch.no_grad()
def key_experiment(names, models, taus_b=np.arange(10.0, 16.01, 1.0), d1=0.010):
    """Proposal Fig. 1(b): the same shallow first wipe d1 leaves table B unchanged (r ~ 0 for tau_B >= 10 N),
    so table B looks exactly like an untouched table. Second depth d2 on table B vs. tau_B; the first
    depth each setting would choose on an untouched table is shown for reference."""
    rows = {}
    for name in names:
        d_first = decide(name, models, 1.0, [], 10.0)
        d2 = []
        for tb in taus_b:
            r1 = float(removal(d1, tb))
            d2.append(decide(name, models, 1.0 - r1, [(d1, r1)], tb))
        rows[name] = (d_first, d2)
    return taus_b, rows


def main() -> None:
    rng = np.random.default_rng(0)
    train_eps = collect(2000, rng)
    data = build_samples(train_eps)
    print(f"Toy data: {len(train_eps)} episodes x {K} wipes = {data['s'].shape[0]} transitions "
          f"(same tau range and depth schedules as the real dataset)")

    models = {
        "A policy": train(Model("policy", history=False), data),
        "B policy + h": train(Model("policy", history=True), data),
        "C WM": train(Model("wm", history=False), data),
        "D WM + h": train(Model("wm", history=True), data),
        "F WM + tau": train(Model("wm", history=False, give_tau=True), data),
    }
    names = ["A policy", "B policy + h", "C WM", "D WM + h", "E oracle", "F WM + tau", "G probe-deepen", "H fixed deep"]

    test_taus = np.random.default_rng(1).uniform(*TAU_RANGE, 500)
    print(f"\nEpisodes of {K} wipes on {len(test_taus)} test tables (tau ~ U[{TAU_RANGE[0]:.0f}, {TAU_RANGE[1]:.0f}] N)")
    print(f"{'setting':<16} {'stain left':>11} {'wipes to clean':>15} {'extra force vs oracle':>22} {'unsafe':>7} {'total J':>8}")
    results = {}
    for name in names:
        res = evaluate(name, models, test_taus, np.random.default_rng(2))
        results[name] = res
        print(f"{name:<16} {res['left']:>11.3f} {res['wipes_to_clean']:>15.2f} {res['excess_force']:>20.1f} N "
              f"{res['unsafe']:>7.3f} {res['J']:>8.3f}")
    print(f"(stain left after {K} wipes; wipes to clean = first wipe with < {100 * CLEAN:.0f} % left, "
          f"{K + 1} = never; extra force = total force over the episode minus the oracle's; "
          f"total J = sum over wipes of r - lambda * F)")

    taus_b, rows = key_experiment(names, models)
    print("\nKey experiment: first wipe d1 = 1.0 cm removes ~nothing on table B (tau_B >= 10 N), so its image is")
    print("unchanged. Second depth d2 (cm) vs. tau_B; 'untouched' = depth chosen on a never-wiped table.")
    print(f"{'setting':<16} {'untouched':>9} | " + " ".join(f"{f'{t:.0f} N':>6}" for t in taus_b)
          + " | r(d1) = " + " ".join(f"{removal(0.010, t):.2f}" for t in taus_b))
    for name in names:
        if name in ("G probe-deepen", "H fixed deep"):
            continue
        d_first, d2 = rows[name]
        print(f"{name:<16} {100 * d_first:>9.2f} | " + " ".join(f"{100 * x:>6.2f}" for x in d2))

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        styles = {"A policy": "s--", "B policy + h": "s-", "C WM": "o--", "D WM + h": "o-", "F WM + tau": "^:"}
        for name, st in styles.items():
            ax.plot(taus_b, 100 * np.array(rows[name][1]), st, label=name)
        ax.plot(taus_b, 100 * np.array(rows["E oracle"][1]), "k-", lw=2, alpha=0.4, label="E oracle")
        ax.set(xlabel="tau of table B (N)", ylabel="second depth d2 on table B (cm)",
               title="Toy key experiment: first wipe 1 cm left table B unchanged")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "key_experiment.png", dpi=110)
        print(f"\nSaved {OUT / 'key_experiment.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
