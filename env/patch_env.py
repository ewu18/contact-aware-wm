"""Spatial wiping task: a hidden tau MAP on the table and one depth per patch (PatchWipeEnv).

What changes with respect to WipeEnv (one tau per table, one depth per wipe):

  * The cleaning threshold is a map tau(x, y): the table is split into a few regions, each with its
    own tau. The map belongs to the table and is shared by all stains on it.
  * An action is a small depth image: the workspace is divided into n_lines x n_segments patches
    (default 6 x 3) and the action gives one depth per patch; depth <= 0 skips the patch.
  * Each patch is wiped by its own short stroke: the arm starts from the reset state, moves above the
    start of the stroke, presses to the commanded depth, slides along the patch, and lifts. Strokes are
    therefore independent of each other, and the physics of a stroke depends only on (patch, depth),
    which is what env/patch_cache.py relies on.
  * Only sliding counts: a cell accumulates force and contact time while the pad slides over it, not
    while the pad is pressed down or lifted in place (scrubbing needs motion; otherwise every stroke
    would leave an under-cleaned disk where the force was still ramping up). Brief contact
    counts less: a stroke's removal in a cell is scaled by a ramp of its contact time there (0 below
    0.05 s, full from 0.25 s; about 1 s under the middle of the pad). Cells only grazed by the rim of
    the pad would otherwise get a pass-averaged force made of a handful of samples of an oscillating
    signal; they lie well inside a neighbouring stroke.
  * Every stroke is its own pass of the removal rule: r = sigmoid((f_bar - tau(cell)) / w) with the
    stroke's pass-averaged force, and s <- s * (1 - r). Neighbouring strokes overlap a little so that
    no cell is missed (up to 3 cm along a line, 1.2 cm between lines); cells in an overlap are wiped by
    both strokes, and the order does not matter.
  * Stains are larger ("spills" of two or three blob clusters), so that one stain usually lies on more
    than one tau region.
  * Cost: the force of a stroke is its mean contact force while sliding; the action's force is the sum
    over the executed strokes divided by the number of patches, so wiping every patch at the same depth
    costs about what the full zig-zag wipe did, and skipping patches saves in proportion.

    env = PatchWipeEnv()
    image = env.reset(tau_seed=0, stain_seed=0)
    image, info = env.step(np.full((6, 3), 0.015))     # or a flat array of 18 depths

Privileged quantities in `info` (tau map, forces, stain amounts) are for supervision and evaluation only.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from env.controller import min_jerk
from env.scene import SceneConfig
from env.stain import StainConfig, removal_fraction
from env.task import TAU_RANGE
from env.wipe_env import WipeConfig, WipeEnv


@dataclass
class PatchConfig:
    n_lines: int = 6               # strokes side by side (along x, far line first)
    n_segments: int = 3            # strokes along each line (along y)
    slide_speed: float = 0.03      # m/s, mean speed along a stroke (the zig-zag's 24 cm in 8 s)
    end_inset: float = 0.015       # m: strokes stop this far from an inner patch boundary (the pad's
                                   # round end still reaches past the boundary, so no cell is missed)
    contact_ramp: tuple = (0.05, 0.25)   # s of sliding contact on a cell: no removal below, full removal above
    crop_margin: int = 3           # cells added around the area a stroke can touch


def random_tau_map(n: int, rng: np.random.Generator, n_regions: int | None = None,
                   tau_range: tuple = TAU_RANGE) -> np.ndarray:
    """Piecewise-constant tau map on an n x n grid: 2 or 3 regions with straight boundaries.

    Regions are the Voronoi cells of random seed points (kept at least 0.3 n apart so that no region
    is a sliver); each region draws its tau uniformly from tau_range.
    """
    k = int(rng.integers(2, 4)) if n_regions is None else n_regions
    while True:
        seeds = rng.uniform(0.1 * n, 0.9 * n, size=(k, 2))
        d = np.linalg.norm(seeds[:, None] - seeds[None], axis=-1)
        if k == 1 or d[np.triu_indices(k, 1)].min() >= 0.3 * n:
            break
    taus = rng.uniform(*tau_range, size=k)
    ii, jj = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    dist = (ii[..., None] - seeds[:, 0]) ** 2 + (jj[..., None] - seeds[:, 1]) ** 2
    return taus[np.argmin(dist, axis=-1)]


def random_spill(n: int, rng: np.random.Generator, margin_cells: int = 0, max_tries: int = 200) -> np.ndarray:
    """A larger stain on an n x n grid: the union of two or three blob clusters placed anywhere inside
    the margin (each cluster is built like env.stain.random_stain). Returns amounts in [0, 1]."""
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    inner = np.zeros((n, n), dtype=bool)
    inner[margin_cells:n - margin_cells, margin_cells:n - margin_cells] = True
    for _ in range(max_tries):
        amount = np.zeros((n, n))
        for _ in range(rng.integers(2, 4)):
            center = rng.uniform(0.25 * n, 0.75 * n, size=2)
            field = np.zeros((n, n))
            for _ in range(rng.integers(3, 7)):
                c = center + rng.normal(0, 0.08 * n, size=2)
                sx, sy = rng.uniform(0.04, 0.12, size=2) * n
                field += np.exp(-0.5 * (((ii - c[0]) / sx) ** 2 + ((jj - c[1]) / sy) ** 2))
            level = rng.uniform(0.35, 0.6)
            amount = np.maximum(amount, np.clip((field - level) / 0.15, 0.0, 1.0))
        if amount.sum() > 0 and not np.any(amount[~inner] > 0):
            return amount
    raise RuntimeError("could not place a spill inside the margin; reduce margin_cells or blob sizes")


class PatchWipeEnv(WipeEnv):
    def __init__(self, scene: SceneConfig = SceneConfig(), stain_cfg: StainConfig = StainConfig(),
                 cfg: WipeConfig = WipeConfig(), patch_cfg: PatchConfig = PatchConfig(),
                 menagerie_dir: str = "mujoco_menagerie"):
        if cfg.physical_park:
            raise ValueError("PatchWipeEnv resets the arm before every stroke (no physical parking)")
        super().__init__(scene, stain_cfg, cfg, menagerie_dir)
        self.patch_cfg = patch_cfg
        self.n_lines, self.n_segments = patch_cfg.n_lines, patch_cfg.n_segments
        self.n_patches = self.n_lines * self.n_segments
        wx, wy = scene.workspace_center_xy
        reach = scene.workspace_half_size - scene.pad_radius
        self.line_x = np.linspace(wx + reach, wx - reach, self.n_lines)        # far line first
        half = scene.workspace_half_size
        self.segment_y = np.linspace(wy - half, wy + half, self.n_segments + 1)   # patch boundaries along y
        # Stroke p = line * n_segments + segment: pad center from (x, y0) to (x, y1). The outer ends go as
        # far as the zig-zag did; inner ends stop end_inset before the patch boundary.
        ends = [(wy - reach if s == 0 else self.segment_y[s] + patch_cfg.end_inset,
                 wy + reach if s == self.n_segments - 1 else self.segment_y[s + 1] - patch_cfg.end_inset)
                for s in range(self.n_segments)]
        self.strokes = [(np.array([x, y0]), np.array([x, y1])) for x in self.line_x for y0, y1 in ends]
        self.crops = [self._crop_of(a, b) for a, b in self.strokes]
        self.patch_index = self._patch_index_map()
        self.tau_map = np.full((self.field.n, self.field.n), float(stain_cfg.tau))

    # ----- public API -----
    def reset(self, tau_map: np.ndarray | float | None = None, tau_seed: int | None = None,
              stain_seed: int | None = None, amount: np.ndarray | None = None) -> np.ndarray:
        """New table: hidden tau map (given, a scalar for a uniform table, or random from tau_seed) and a stain."""
        n = self.field.n
        if tau_map is None:
            tau_map = random_tau_map(n, np.random.default_rng(tau_seed))
        self.tau_map = np.broadcast_to(np.asarray(tau_map, dtype=float), (n, n)).copy()
        return self.new_stain(stain_seed, amount)

    def new_stain(self, stain_seed: int | None = None, amount: np.ndarray | None = None) -> np.ndarray:
        """A new spill on the SAME table (tau map unchanged), replacing whatever is left of the old one."""
        if amount is None:
            margin = int(np.ceil(self.scene.pad_radius / self.stain_cfg.resolution))
            amount = random_spill(self.field.n, np.random.default_rng(stain_seed), margin_cells=margin)
        self.field.set_amount(amount)
        self.field.reset_accumulators()
        return self.render()

    def step(self, action) -> tuple[np.ndarray, dict]:
        """Wipe the patches with depth > 0 (m below the table), one stroke each. Returns image and info."""
        depths = np.asarray(action, dtype=float).reshape(self.n_patches)
        amount_before = self.field.amount.copy()
        amount = self.field.amount
        forces = np.zeros(self.n_patches)
        peak, other = 0.0, 0
        for p in np.flatnonzero(depths > 0):
            phys = self._stroke_physics(int(p), float(depths[p]))
            crop = self.crops[p]
            sub = amount[crop]                       # view: the stroke is its own pass of the removal rule
            sub *= 1.0 - self.stroke_removal(phys, self.tau_map[crop])
            forces[p] = phys["slide_force"]
            peak = max(peak, phys["max_avg_force"])
            other += phys["other_contacts"]
        before_total = amount_before.sum()
        remaining = float(amount.sum() / before_total) if before_total > 0 else 0.0
        info = {
            "action": depths.reshape(self.n_lines, self.n_segments).copy(),
            "removed_fraction": 1.0 - remaining if before_total > 0 else 0.0,   # of the stain present before
            "remaining_stain": remaining,
            "mean_force": float(forces.sum() / self.n_patches),   # N, averaged over ALL patches (skipped = 0)
            "stroke_force": forces.reshape(self.n_lines, self.n_segments),   # N per patch while sliding
            "max_avg_force": float(peak),                         # largest 0.5 s moving average of any stroke
            "n_strokes": int((depths > 0).sum()),
            "other_contacts": int(other),
            "tau_map": self.tau_map,
            "amount_before": amount_before,
            "amount_after": amount.copy(),
        }
        self.field.reset_accumulators()
        return self.render(), info

    def stroke_removal(self, phys: dict, tau: np.ndarray) -> np.ndarray:
        """Fraction removed in each cell of a stroke's crop: sigmoid((f_bar - tau) / w), scaled by the
        contact-time ramp (0 where the stroke barely touched the cell)."""
        t0, t1 = self.patch_cfg.contact_ramp
        contact = phys["contact_time"]
        covered = contact > t0
        r = np.zeros(contact.shape)
        f_bar = phys["force_time"][covered] / contact[covered]
        weight = np.clip((contact[covered] - t0) / (t1 - t0), 0.0, 1.0)
        r[covered] = weight * removal_fraction(f_bar, tau[covered], self.stain_cfg.width)
        return r

    def action_image(self, action) -> np.ndarray:
        """The action as a depth per stain-grid cell (each cell takes the depth of the patch it belongs to)."""
        return np.asarray(action, dtype=float).reshape(self.n_patches)[self.patch_index]

    # ----- internals -----
    def _stroke_physics(self, p: int, depth: float) -> dict:
        """MuJoCo simulation of stroke p at this depth, from the reset arm state.

        Returns force_time and contact_time on the stroke's crop of the stain grid (sliding only), the
        mean contact force while sliding, the largest 0.5 s moving average of the force, and the number
        of contacts other than pad-table.
        """
        c, z = self.cfg, self.scene.table_height
        m, d = self.model, self.data
        self._reset_arm()
        self.field.reset_accumulators()
        a, b = self.strokes[p]
        p0, p1 = np.array([a[0], a[1], z - depth]), np.array([b[0], b[1], z - depth])
        up = np.array([0.0, 0.0, depth + c.hover])
        slide_time = float(np.linalg.norm(b - a)) / self.patch_cfg.slide_speed
        segments = [(self.ctrl.tcp_pose(d)[0], p0 + up, c.approach_time, False),
                    (p0 + up, p0, c.press_time, False),
                    (p0, p1, slide_time, True),
                    (p1, p1 + up, c.lift_time, False)]
        half_t, gap = self.scene.pad_half_thickness, self.stain_cfg.contact_gap
        forces, slide_forces, other, touched = [], [], 0, False
        for q0, q1, duration, sliding in segments:
            n = int(round(duration / self.dt))
            for k in range(n):
                pos_des, vel_des = min_jerk(q0, q1, duration, (k + 1) * self.dt)
                vel_des = vel_des * np.array([1.0, 1.0, 0.0])
                torque = self.ctrl.compute(d, pos_des, self.rot_des, np.concatenate([vel_des, np.zeros(3)]))
                self.ctrl.apply(d, torque)
                mujoco.mj_step(m, d)
                force, _, _ = self.contact.read(d)
                other += self.contact.other_contacts(d)
                pad_pos = d.geom_xpos[self.pad_id]
                on_table = pad_pos[2] - half_t - z < gap
                if on_table:
                    touched = True
                    if sliding:
                        self.field.accumulate(pad_pos[:2], force, self.dt)
                if sliding:
                    slide_forces.append(force)
                if touched:
                    forces.append(force)
                if self.on_step is not None:
                    self.on_step(force)
        crop = self.crops[p]
        force_time, contact_time = self.field.force_time[crop].copy(), self.field.contact_time[crop].copy()
        assert np.isclose(contact_time.sum(), self.field.contact_time.sum()), "stroke touched cells outside its crop"
        self.field.reset_accumulators()
        win = int(c.force_window / self.dt)
        f_avg = np.convolve(forces, np.ones(win) / win, mode="valid") if len(forces) >= win else np.array([])
        return {"force_time": force_time, "contact_time": contact_time,
                "slide_force": float(np.mean(slide_forces)),
                "max_avg_force": float(f_avg.max()) if len(f_avg) else 0.0,
                "other_contacts": int(other)}

    def _crop_of(self, a: np.ndarray, b: np.ndarray) -> tuple[slice, slice]:
        """Slices of the stain grid that contain every cell stroke a -> b can touch."""
        f, r, mg = self.field, self.scene.pad_radius, self.patch_cfg.crop_margin
        lo = np.floor((np.minimum(a, b) - r - f.origin) / f.res).astype(int) - mg
        hi = np.ceil((np.maximum(a, b) + r - f.origin) / f.res).astype(int) + mg
        lo, hi = np.clip(lo, 0, f.n), np.clip(hi, 0, f.n)
        return slice(lo[0], hi[0]), slice(lo[1], hi[1])

    def _patch_index_map(self) -> np.ndarray:
        """Patch that each stain-grid cell belongs to (nearest line, segment containing its y)."""
        x, y = self.field.cell_centers()
        line = np.argmin(np.abs(x[..., None] - self.line_x), axis=-1)
        seg = np.clip(np.searchsorted(self.segment_y, y, side="right") - 1, 0, self.n_segments - 1)
        return line * self.n_segments + seg
