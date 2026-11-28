"""Step 8: environment acceptance, and the numbers for the depth cost (lambda) and safety limit (F_max).

The wipe dynamics do not depend on tau: tau only enters the removal rule at the end of an action. So
each depth is simulated once per stain, and the removal for any tau is recomputed from the per-cell
pass-averaged force map (info["pass_force"]). One direct env.step with a given tau checks that this
shortcut gives the same number.

Checks:
  1. Removal in one wipe rises smoothly and monotonically with depth d, for every tau.
  2. Changing tau shifts the curve: the depth for 50 % removal is linear in tau.
  3. The response does not depend on the stain shape (two different stains).
Then it prints the cost terms (values in env/task.py):
  - d95(tau): smallest depth that removes >= 95 % in one wipe (the oracle's single-wipe choice),
  - the depth where the 0.5 s peak force reaches F_max (deeper = unsafe),
  - with J(d) = removal - lambda * F_bar, the depth that maximizes J for each tau.

Usage:
    python scripts/check_env.py           # about 25 wipes, a few minutes
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.stain import removal_fraction  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, TAU_RANGE  # noqa: E402
from env.wipe_env import WipeEnv  # noqa: E402

DEPTHS = np.round(np.arange(0.0025, 0.03001, 0.0025), 4)   # 0.25 ... 3.0 cm
TAUS = np.arange(4.0, 18.01, 2.0)                          # N
STAIN_SEEDS = [0, 1]
LAMBDA = LAMBDA_FORCE  # 1/N, force cost in J = removal - lambda * F_bar (env/task.py)
OUT = Path("outputs/step8")


def removal_for_tau(info: dict, tau: float, width: float) -> float:
    """Fraction of the stain removed by this wipe if the table had threshold tau."""
    s = info["amount_before"]
    f = info["pass_force"]
    r = np.where(np.isnan(f), 0.0, removal_fraction(np.nan_to_num(f), tau, width))
    return float((s * r).sum() / s.sum())


def crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """Smallest x where the increasing curve y(x) reaches `level` (linear interpolation); NaN if never."""
    above = np.nonzero(y >= level)[0]
    if len(above) == 0:
        return float("nan")
    k = above[0]
    if k == 0:
        return float(x[0])
    return float(x[k - 1] + (level - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1]))


def main() -> None:
    env = WipeEnv()
    w = env.stain_cfg.width
    removal = np.zeros((len(STAIN_SEEDS), len(DEPTHS), len(TAUS)))
    mean_force = np.zeros((len(STAIN_SEEDS), len(DEPTHS)))
    peak_force = np.zeros((len(STAIN_SEEDS), len(DEPTHS)))
    t0 = time.perf_counter()
    for a, seed in enumerate(STAIN_SEEDS):
        for b, d in enumerate(DEPTHS):
            env.reset(tau=10.0, stain_seed=seed)
            _, info = env.step(d)
            assert info["stain_coverage"] == 1.0 and info["other_contacts"] == 0
            mean_force[a, b] = info["mean_force"]
            peak_force[a, b] = info["max_avg_force"]
            for c, tau in enumerate(TAUS):
                removal[a, b, c] = removal_for_tau(info, tau, w)
    print(f"Ran {len(STAIN_SEEDS) * len(DEPTHS)} wipes in {time.perf_counter() - t0:.0f} s "
          f"(all with full stain coverage and no other contacts)")

    # Shortcut check: a direct step with tau = 14 N at d = 2 cm must match the recomputed value.
    env.reset(tau=14.0, stain_seed=0)
    _, direct = env.step(0.020)
    b = int(np.argmin(np.abs(DEPTHS - 0.020)))
    c = int(np.argmin(np.abs(TAUS - 14.0)))
    print(f"Shortcut check (tau = 14 N, d = 2 cm): direct step {direct['removed_fraction']:.4f}, "
          f"recomputed {removal[0, b, c]:.4f}")
    env.close()

    R = removal.mean(axis=0)  # average over stains
    print(f"\nRemoval in one wipe (mean of {len(STAIN_SEEDS)} stains); F_bar = pass-averaged force on the stain, "
          f"F_peak = max 0.5 s average")
    print(f"{'d (cm)':>6} {'F_bar':>6} {'F_peak':>7} | " + " ".join(f"{f'tau={t:.0f}':>7}" for t in TAUS))
    for b, d in enumerate(DEPTHS):
        print(f"{100 * d:>6.2f} {mean_force[:, b].mean():>6.2f} {peak_force[:, b].max():>7.2f} | "
              + " ".join(f"{R[b, c]:>7.3f}" for c in range(len(TAUS))))

    monotonic = bool(np.all(np.diff(removal, axis=1) >= -1e-6))
    stain_gap = float(np.abs(removal[0] - removal[1]).max())
    print(f"\n1. Monotonic in d for every tau and stain: {monotonic}")
    d50 = np.array([crossing(DEPTHS, R[:, c], 0.5) for c in range(len(TAUS))])
    ok = ~np.isnan(d50)
    slope, intercept = np.polyfit(TAUS[ok], d50[ok], 1)
    fit = slope * TAUS[ok] + intercept
    r2 = 1 - np.sum((d50[ok] - fit) ** 2) / np.sum((d50[ok] - d50[ok].mean()) ** 2)
    print("2. Depth for 50 % removal: " + ", ".join(f"tau={t:.0f}: {100 * x:.2f} cm" for t, x in zip(TAUS, d50)))
    print(f"   linear fit d50 = {100 * slope:.3f} cm/N * tau + {100 * intercept:.2f} cm, R^2 = {r2:.4f} "
          f"(1 N of tau = {100 * slope:.3f} cm of depth; 1 / K_eff = {100 / 750:.3f} cm/N)")
    print(f"3. Largest removal difference between the two stains: {stain_gap:.4f}")

    print(f"\nCost terms (env/task.py: F_max = {F_MAX:.0f} N, lambda = {LAMBDA} per N, "
          f"tau range = {TAU_RANGE[0]:.0f}-{TAU_RANGE[1]:.0f} N)")
    peak = peak_force.max(axis=0)
    d_unsafe = crossing(DEPTHS, peak, F_MAX)
    print(f"  0.5 s peak force reaches F_max at d = {100 * d_unsafe:.2f} cm -> deeper wipes are unsafe")
    F = mean_force.mean(axis=0)
    print(f"  {'tau':>4} {'d95 (oracle, 1 wipe)':>21} {'F at d95':>9} {'argmax J':>9} {'removal there':>14} {'safe d95':>9}")
    for c, tau in enumerate(TAUS):
        d95 = crossing(DEPTHS, R[:, c], 0.95)
        f95 = np.interp(d95, DEPTHS, F) if not np.isnan(d95) else float("nan")
        J = R[:, c] - LAMBDA * F
        J[peak > F_MAX] = -np.inf
        k = int(np.argmax(J))
        safe = (not np.isnan(d95)) and d95 < d_unsafe
        print(f"  {tau:>4.0f} {100 * d95:>18.2f} cm {f95:>7.1f} N {100 * DEPTHS[k]:>6.2f} cm {R[k, c]:>14.3f} {str(safe):>9}")

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "response.npz", depths=DEPTHS, taus=TAUS, removal=removal, mean_force=mean_force,
             peak_force=peak_force)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for c, tau in enumerate(TAUS):
            axes[0].plot(100 * DEPTHS, R[:, c], "o-", ms=3, label=f"tau = {tau:.0f} N")
        axes[0].axvline(100 * d_unsafe, color="r", ls="--", label=f"F_max = {F_MAX:.0f} N")
        axes[0].set(xlabel="depth d (cm)", ylabel="fraction removed in one wipe", title="Removal vs. depth")
        axes[0].legend(fontsize=7)
        axes[1].plot(100 * DEPTHS, F, "o-", label="F_bar (pass-averaged, on stain)")
        axes[1].plot(100 * DEPTHS, peak, "s-", label="F_peak (max 0.5 s average)")
        axes[1].axhline(F_MAX, color="r", ls="--", label="F_max")
        axes[1].set(xlabel="depth d (cm)", ylabel="force (N)", title="Force vs. depth")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "response.png", dpi=110)
        print(f"\nSaved {OUT / 'response.png'} and {OUT / 'response.npz'}")
    except ImportError:
        print("matplotlib not installed: skipping plot")


if __name__ == "__main__":
    main()
