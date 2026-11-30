"""Step 5: stain grid and removal rule.

The stain lives on a square grid covering the workspace on the table top. Each cell stores the stain
amount s in [0, 1] (1 = fully stained, 0 = clean).

Removal rule, applied once per wiping action:
  1. While the pad is on the table, every cell under the pad disk accumulates force * dt and dt.
     Steps where the pad briefly loses contact (force 0) still count, so the result is the true
     time-average of the pressing force while the pad was over that cell.
  2. After the action, each covered cell has a pass-averaged force f_bar = sum(F dt) / sum(dt).
  3. The fraction of stain removed is r = sigmoid((f_bar - tau) / w), and s <- s * (1 - r).
     Cells the pad never touched are unchanged.

tau (N) is the hidden cleaning threshold: the force needed to remove half of the stain in one pass.
w (N) sets how sharp the transition is. We use the pass-averaged force rather than the instantaneous
force because the instantaneous force oscillates while sliding (step 4), and the sigmoid would turn
that oscillation into noise.

Grid convention: index i runs along world +x, index j along world +y; cell (i, j) has its center at
(x0 + (i + 0.5) * res, y0 + (j + 0.5) * res), where (x0, y0) is the workspace corner.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class StainConfig:
    resolution: float = 0.002   # m per cell
    tau: float = 10.0           # N, hidden cleaning threshold (varied per table)
    width: float = 1.0          # N, sigmoid width of the removal rule
    contact_gap: float = 0.001  # m, pad counts as "on the table" when its face is within this height


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def removal_fraction(f_bar, tau: float, width: float):
    """Fraction of stain removed in one pass at pass-averaged force f_bar (N)."""
    return sigmoid((np.asarray(f_bar) - tau) / width)


class StainField:
    def __init__(self, center_xy, half_size: float, pad_radius: float, cfg: StainConfig = StainConfig()):
        self.cfg = cfg
        self.res = cfg.resolution
        self.n = int(round(2 * half_size / self.res))
        self.origin = np.array(center_xy, dtype=float) - half_size  # (x0, y0): corner of the grid
        self.amount = np.zeros((self.n, self.n))
        # Cell offsets (di, dj) inside the pad disk, relative to the cell under the pad center.
        r_cells = pad_radius / self.res
        k = int(np.ceil(r_cells))
        di, dj = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij")
        inside = di**2 + dj**2 <= r_cells**2
        self._disk_di, self._disk_dj = di[inside], dj[inside]
        self.reset_accumulators()

    # ----- stain state -----
    def set_amount(self, amount: np.ndarray) -> None:
        assert amount.shape == (self.n, self.n)
        self.amount = np.clip(amount.astype(float), 0.0, 1.0)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """World x and y coordinates of every cell center, each of shape (n, n)."""
        c = (np.arange(self.n) + 0.5) * self.res
        return np.meshgrid(self.origin[0] + c, self.origin[1] + c, indexing="ij")

    # ----- removal rule -----
    def reset_accumulators(self) -> None:
        self.force_time = np.zeros((self.n, self.n))
        self.contact_time = np.zeros((self.n, self.n))

    def accumulate(self, pad_xy, force: float, dt: float) -> None:
        """Add one simulation step with the pad on the table, centered at pad_xy, pressing with force."""
        ci = int(np.floor((pad_xy[0] - self.origin[0]) / self.res))
        cj = int(np.floor((pad_xy[1] - self.origin[1]) / self.res))
        i, j = ci + self._disk_di, cj + self._disk_dj
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        self.force_time[i[ok], j[ok]] += force * dt
        self.contact_time[i[ok], j[ok]] += dt

    def pass_average_force(self) -> np.ndarray:
        """Pass-averaged force per cell (N); NaN where the pad never touched the cell."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.contact_time > 0, self.force_time / self.contact_time, np.nan)

    def preview_amount(self, tau: float | None = None) -> np.ndarray:
        """Stain amount if the current pass ended now (the rule applied to the force so far; no state change).

        A cell's outcome is fixed once the pad has left it for good, so during a wipe this shows the cells
        already wiped in their final state (for visualization)."""
        tau = self.cfg.tau if tau is None else tau
        covered = self.contact_time > 0
        r = np.zeros_like(self.amount)
        r[covered] = removal_fraction(self.force_time[covered] / self.contact_time[covered], tau, self.cfg.width)
        return self.amount * (1.0 - r)

    def apply_removal(self, tau: float | None = None) -> dict:
        """Apply the removal rule for the finished action, reset the accumulators, return statistics."""
        tau = self.cfg.tau if tau is None else tau
        f_bar = self.pass_average_force()
        covered = self.contact_time > 0
        r = np.zeros_like(self.amount)
        r[covered] = removal_fraction(f_bar[covered], tau, self.cfg.width)
        before = self.amount.sum()
        self.amount = self.amount * (1.0 - r)
        after = self.amount.sum()
        stats = {
            "removed_fraction": 0.0 if before == 0 else 1.0 - after / before,
            "covered_cells": int(covered.sum()),
            "mean_force_covered": float(np.nanmean(f_bar)) if covered.any() else 0.0,
        }
        self.reset_accumulators()
        return stats


def random_stain(n: int, rng: np.random.Generator, margin_cells: int = 0, max_tries: int = 100) -> np.ndarray:
    """Irregular stain on an n x n grid: a thresholded sum of random Gaussian blobs with soft edges.

    Returns amounts in [0, 1]. Samples that would come closer than margin_cells to the grid border are
    rejected and redrawn (rather than clipped, which would leave straight cut edges), so a wiping path
    that covers the grid interior covers the whole stain.
    """
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    inner = np.zeros((n, n), dtype=bool)
    inner[margin_cells:n - margin_cells, margin_cells:n - margin_cells] = True
    for _ in range(max_tries):
        center = rng.uniform(0.3 * n, 0.7 * n, size=2)
        field = np.zeros((n, n))
        for _ in range(rng.integers(3, 7)):
            c = center + rng.normal(0, 0.08 * n, size=2)
            sx, sy = rng.uniform(0.04, 0.12, size=2) * n
            field += np.exp(-0.5 * (((ii - c[0]) / sx) ** 2 + ((jj - c[1]) / sy) ** 2))
        level = rng.uniform(0.35, 0.6)
        amount = np.clip((field - level) / 0.15, 0.0, 1.0)  # soft edge over a small band of field values
        if amount.sum() > 0 and not np.any(amount[~inner] > 0):
            return amount
    raise RuntimeError("could not place a stain inside the margin; reduce margin_cells or blob sizes")
