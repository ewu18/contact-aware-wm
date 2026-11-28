"""Step 5 check: stain grid and removal rule.

Part 1 (generator): draw a few random stains and report their size.
Part 2 (rule only, no physics): feed the removal rule a known force and check the result exactly.
Part 3 (with physics): on a fully stained grid, wipe one straight 20 cm stroke at depth d and check
  - the cleaned band is as wide as the pad and nothing outside it changes,
  - inside the band, removal matches sigmoid((f_bar - tau) / w) with the measured pass-averaged force,
  - removal rises smoothly with d, and changing tau shifts the curve (preview of step 8).

Usage:
    python scripts/check_stain.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.contact import PadTableContact  # noqa: E402
from env.controller import ImpedanceController, ImpedanceGains, min_jerk  # noqa: E402
from env.scene import SceneConfig, build_spec  # noqa: E402
from env.stain import StainConfig, StainField, random_stain, removal_fraction  # noqa: E402

DEPTHS = [0.005, 0.010, 0.0125, 0.015, 0.0175, 0.020, 0.025, 0.030]  # m
TAUS = [6.0, 10.0, 14.0]   # N, for the curve-shift preview
STROKE = 0.20              # m, stroke length along +x through the workspace center
STROKE_TIME = 8.0          # s (2.5 cm/s on average)
OUT = Path("outputs/step5")


def part1_generator(scene_cfg: SceneConfig, stain_cfg: StainConfig):
    field = StainField(scene_cfg.workspace_center_xy, scene_cfg.workspace_half_size, scene_cfg.pad_radius, stain_cfg)
    margin = int(np.ceil(scene_cfg.pad_radius / stain_cfg.resolution))
    stains = [random_stain(field.n, np.random.default_rng(seed), margin_cells=margin) for seed in range(6)]
    cell_area_cm2 = (100 * stain_cfg.resolution) ** 2
    areas = [float((s > 0.5).sum() * cell_area_cm2) for s in stains]
    print(f"Part 1: grid {field.n} x {field.n} cells of {1000 * stain_cfg.resolution:.0f} mm "
          f"({200 * scene_cfg.workspace_half_size:.0f} x {200 * scene_cfg.workspace_half_size:.0f} cm)")
    print("  stained area of 6 random stains (cm^2): " + ", ".join(f"{a:.0f}" for a in areas))
    print(f"  all stains stay >= {margin} cells ({1000 * margin * stain_cfg.resolution:.0f} mm) from the border: "
          f"{all(s[:margin].sum() == 0 and s[-margin:].sum() == 0 and s[:, :margin].sum() == 0 and s[:, -margin:].sum() == 0 for s in stains)}")
    return stains


def part2_rule(scene_cfg: SceneConfig, stain_cfg: StainConfig) -> None:
    field = StainField(scene_cfg.workspace_center_xy, scene_cfg.workspace_half_size, scene_cfg.pad_radius, stain_cfg)
    field.set_amount(np.ones((field.n, field.n)))
    center = np.array(scene_cfg.workspace_center_xy)
    # Pad sits still for 1 s: 0.5 s at 8 N and 0.5 s at 12 N -> pass-averaged force 10 N = tau -> r = 0.5.
    for _ in range(250):
        field.accumulate(center, 8.0, 0.002)
    for _ in range(250):
        field.accumulate(center, 12.0, 0.002)
    covered = field.contact_time > 0
    stats = field.apply_removal(tau=10.0)
    expected_cells = len(field._disk_di)
    ok_inside = np.allclose(field.amount[covered], 0.5)
    ok_outside = np.all(field.amount[~covered] == 1.0)
    print("Part 2: rule only (pad still, average force = tau = 10 N)")
    print(f"  covered cells = {stats['covered_cells']} (pad disk = {expected_cells}); "
          f"remaining stain under pad = {field.amount[covered].mean():.3f} (expected 0.500): {ok_inside}; "
          f"cells outside untouched: {ok_outside}")


class StrokeSim:
    def __init__(self, scene_cfg: SceneConfig, stain_cfg: StainConfig):
        self.cfg, self.stain_cfg = scene_cfg, stain_cfg
        self.model = build_spec("mujoco_menagerie", scene_cfg).compile()
        self.ctrl = ImpedanceController(self.model)
        self.contact = PadTableContact(self.model)
        self.pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "panda/pad")
        self.dt = self.model.opt.timestep
        self.k_eff = 1.0 / (1.0 / ImpedanceGains().k_pos[2] + 1.0 / scene_cfg.sponge_stiffness)
        wx, wy = scene_cfg.workspace_center_xy
        self.start = np.array([wx - STROKE / 2, wy, scene_cfg.table_height])
        self.end = np.array([wx + STROKE / 2, wy, scene_cfg.table_height])

        data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, data, mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "panda/home"))
        mujoco.mj_forward(self.model, data)
        home, self.rot_des = self.ctrl.tcp_pose(data)
        hover = self.start + np.array([0, 0, 0.02])
        self._run(data, [(home, hover, 2.5), (hover, hover, 0.5)], field=None)
        self.hover_state = data

    def _run(self, data, segments, field):
        table_z = self.cfg.table_height
        half_t = self.cfg.pad_half_thickness
        for p0, p1, duration in segments:
            n = int(round(duration / self.dt))
            for k in range(n):
                pos_des, vel_des = min_jerk(p0, p1, duration, (k + 1) * self.dt)
                vel_des = vel_des * np.array([1.0, 1.0, 0.0])  # no vertical feedforward (see step 4)
                tau = self.ctrl.compute(data, pos_des, self.rot_des, np.concatenate([vel_des, np.zeros(3)]))
                self.ctrl.apply(data, tau)
                mujoco.mj_step(self.model, data)
                if field is not None:
                    pad_pos = data.geom_xpos[self.pad_id]
                    if pad_pos[2] - half_t - table_z < self.stain_cfg.contact_gap:
                        force, _, _ = self.contact.read(data)
                        field.accumulate(pad_pos[:2], force, self.dt)

    def stroke(self, depth: float) -> StainField:
        """One straight stroke at depth d over a fully stained grid; returns the field with accumulators."""
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.hover_state)
        field = StainField(self.cfg.workspace_center_xy, self.cfg.workspace_half_size, self.cfg.pad_radius, self.stain_cfg)
        field.set_amount(np.ones((field.n, field.n)))
        hover = self.start + np.array([0, 0, 0.02])
        a = self.start - np.array([0, 0, depth])
        b = self.end - np.array([0, 0, depth])
        lift = self.end + np.array([0, 0, 0.02])
        self._run(data, [(hover, a, 1.0), (a, a, 0.5), (a, b, STROKE_TIME), (b, b, 0.3), (b, lift, 0.7)], field)
        return field


def part3_strokes(scene_cfg: SceneConfig, stain_cfg: StainConfig):
    sim = StrokeSim(scene_cfg, stain_cfg)
    R = scene_cfg.pad_radius
    res = stain_cfg.resolution
    tau0 = stain_cfg.tau

    ref = StainField(scene_cfg.workspace_center_xy, scene_cfg.workspace_half_size, R, stain_cfg)
    X, Y = ref.cell_centers()
    wy = scene_cfg.workspace_center_xy[1]
    # Band core: well inside the pad path, away from where the stroke starts and stops.
    core = (np.abs(Y - wy) < R - 2 * res) & (X > sim.start[0] + R) & (X < sim.end[0] - R)
    outside = np.abs(Y - wy) > R + 2 * res

    print(f"Part 3: one {100 * STROKE:.0f} cm stroke in {STROKE_TIME:.0f} s on a fully stained grid, tau = {tau0:.0f} N, "
          f"w = {stain_cfg.width:.0f} N")
    print(f"{'d (cm)':>6} {'F_bar (N)':>10} {'K_eff*d':>8} {'removed (band)':>15} {'sigmoid(F_bar)':>15} "
          f"{'sigmoid(K_eff*d)':>17} {'band width':>11} {'changed outside':>16}")
    results = []
    for d in DEPTHS:
        field = sim.stroke(d)
        f_bar = field.pass_average_force()
        f_core = float(np.nanmean(f_bar[core]))
        covered = field.contact_time > 0
        width_cm = 100 * res * covered.any(axis=0).sum()  # extent of the covered band along y
        curves = {tau: float(np.nanmean(removal_fraction(f_bar[core], tau, stain_cfg.width))) for tau in TAUS}
        field.apply_removal(tau=tau0)
        removed_core = 1.0 - float(field.amount[core].mean())
        changed_outside = int((field.amount[outside] != 1.0).sum())
        print(f"{100 * d:>6.2f} {f_core:>10.2f} {sim.k_eff * d:>8.2f} {removed_core:>15.3f} "
              f"{float(removal_fraction(f_core, tau0, stain_cfg.width)):>15.3f} "
              f"{float(removal_fraction(sim.k_eff * d, tau0, stain_cfg.width)):>17.3f} "
              f"{width_cm:>8.1f} cm {changed_outside:>16d}")
        results.append((d, f_core, removed_core, curves, field.amount.copy()))
    removed = [r[2] for r in results]
    print(f"Removal increases with d: {bool(np.all(np.diff(removed) >= -1e-9))}; pad diameter = {200 * R:.0f} cm")
    print("Mean removal in the band for other tau values (same strokes, rule re-applied):")
    print(f"{'d (cm)':>6} " + " ".join(f"{f'tau={t:.0f} N':>10}" for t in TAUS))
    for d, _, _, curves, _ in results:
        print(f"{100 * d:>6.2f} " + " ".join(f"{curves[t]:>10.3f}" for t in TAUS))
    return results


def save_plots(stains, results) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    # Display like the overhead camera: world +x points up and world +y points left. The grid index i runs
    # along +x and j along +y, so flipping both axes puts row 0 at the largest x and column 0 at the largest y.
    def to_img(a):
        return np.flip(a, axis=(0, 1))

    fig, axes = plt.subplots(1, len(stains), figsize=(3 * len(stains), 3))
    for ax, s in zip(axes, stains):
        ax.imshow(to_img(s), cmap="copper_r", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Random stains (view as from the overhead camera: +x up)")
    fig.tight_layout()
    fig.savefig(OUT / "random_stains.png", dpi=100)

    fig = plt.figure(figsize=(16, 6))
    n = len(results)
    for k, (d, f, rem, _, amount) in enumerate(results):
        ax = fig.add_subplot(2, n, k + 1)
        ax.imshow(to_img(amount), cmap="copper_r", vmin=0, vmax=1)
        ax.set_title(f"d={100 * d:.2f} cm\nF={f:.1f} N, removed {rem:.2f}", fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    ax = fig.add_subplot(2, 1, 2)
    d_cm = [100 * r[0] for r in results]
    for tau in TAUS:
        ax.plot(d_cm, [r[3][tau] for r in results], "o-", label=f"tau = {tau:.0f} N")
    ax.set(xlabel="commanded depth d (cm)", ylabel="fraction removed in one stroke", ylim=(-0.05, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "stroke_removal.png", dpi=100)
    print(f"Saved plots to {OUT.resolve()}")


def main() -> None:
    scene_cfg, stain_cfg = SceneConfig(), StainConfig()
    stains = part1_generator(scene_cfg, stain_cfg)
    print()
    part2_rule(scene_cfg, stain_cfg)
    print()
    results = part3_strokes(scene_cfg, stain_cfg)
    save_plots(stains, results)


if __name__ == "__main__":
    main()
