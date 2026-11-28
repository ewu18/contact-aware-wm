"""Step 4 check: commanded depth d -> pad-table normal force.

Part 1 (static press): move to 2 cm above the table, then put the TCP target d below the table surface
and hold. Expected steady force F = K_eff * d, with 1 / K_eff = 1 / K_z + 1 / sponge_stiffness.
Checks: force is monotonic and linear in d, steady (small std), and does not bounce (no loss of contact
once the pad has touched down).

Part 2 (sliding): press at depth d and slide 10 cm along +x, as when wiping. Stain removal will depend
on the force averaged while the pad passes over a spot (about 1 s), so we report both the raw force
spread and the spread of its 0.5 s moving average.

Usage:
    python scripts/check_contact.py           # print the checks; saves plots if matplotlib is installed
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.contact import PadTableContact  # noqa: E402
from env.controller import ImpedanceController, ImpedanceGains, min_jerk  # noqa: E402
from env.scene import SceneConfig, build_spec  # noqa: E402

STATIC_DEPTHS = [0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030]  # m
SLIDE_DEPTHS = [0.010, 0.020, 0.030]                               # m
HOVER = 0.02          # m above the table before pressing
PRESS_TIME = 1.0      # s to move the target from hover to depth d
HOLD_TIME = 1.5       # s holding at depth d
SLIDE_DIST = 0.10     # m
SLIDE_TIME = 4.0      # s (average speed 2.5 cm/s)
AVG_WINDOW = 0.5      # s, moving-average window for the sliding force


class Sim:
    def __init__(self):
        self.cfg = SceneConfig()
        self.model = build_spec("mujoco_menagerie", self.cfg).compile()
        self.ctrl = ImpedanceController(self.model)
        self.contact = PadTableContact(self.model)
        self.dt = self.model.opt.timestep
        self.sponge_qpos = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "panda/sponge")]
        k_z = ImpedanceGains().k_pos[2]
        self.k_eff = 1.0 / (1.0 / k_z + 1.0 / self.cfg.sponge_stiffness)

        # Move once from home to the hover point, then reuse that state for every trial.
        data = mujoco.MjData(self.model)
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "panda/home")
        mujoco.mj_resetDataKeyframe(self.model, data, key)
        mujoco.mj_forward(self.model, data)
        start, self.rot_des = self.ctrl.tcp_pose(data)
        wx, wy = self.cfg.workspace_center_xy
        self.hover = np.array([wx - SLIDE_DIST / 2, wy, self.cfg.table_height + HOVER])
        self.run(data, [(start, self.hover, 2.5), (self.hover, self.hover, 0.5)])
        self.hover_state = data

    def fresh(self) -> mujoco.MjData:
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.hover_state)
        return data

    def run(self, data, segments, log=None):
        """Follow (start, end, duration) TCP target segments; optionally log per-step measurements."""
        for seg_idx, (p0, p1, duration) in enumerate(segments):
            n = int(round(duration / self.dt))
            for k in range(n):
                pos_des, vel_des = min_jerk(p0, p1, duration, (k + 1) * self.dt)
                # No vertical velocity feedforward: once the pad touches the table it cannot follow a
                # downward-moving target, and the damping term would then push D_z * v_des on top of
                # the spring force, overshooting the commanded force.
                vel_des = vel_des * np.array([1.0, 1.0, 0.0])
                tau = self.ctrl.compute(data, pos_des, self.rot_des, np.concatenate([vel_des, np.zeros(3)]))
                self.ctrl.apply(data, tau)
                mujoco.mj_step(self.model, data)
                if log is not None:
                    f_n, _, n_pts = self.contact.read(data)
                    log.append((seg_idx, data.time, f_n, n_pts, self.contact.other_contacts(data),
                                -data.qpos[self.sponge_qpos]))
        return log


def static_trials(sim: Sim):
    rows, traces = [], {}
    for d in STATIC_DEPTHS:
        data = sim.fresh()
        press = sim.hover.copy()
        press[2] = sim.cfg.table_height - d
        log = np.array(sim.run(data, [(sim.hover, press, PRESS_TIME), (press, press, HOLD_TIME)], log=[]))
        force, n_pts, other, compression = log[:, 2], log[:, 3], log[:, 4], log[:, 5]
        hold = log[:, 0] == 1
        steady = force[hold][-int(0.5 / sim.dt):]
        touched = np.nonzero(n_pts > 0)[0]
        lost_after_touch = int(np.sum(n_pts[touched[0]:] == 0)) if len(touched) else 0
        overshoot = (force.max() / steady.mean() - 1) * 100 if steady.mean() > 0 else 0.0
        rows.append((d, steady.mean(), steady.std(), overshoot, lost_after_touch, compression.max(), other.max()))
        traces[d] = (log[:, 1] - log[0, 1], force)
    return rows, traces


def slide_trials(sim: Sim):
    rows, traces = [], {}
    win = int(AVG_WINDOW / sim.dt)
    for d in SLIDE_DEPTHS:
        data = sim.fresh()
        press = sim.hover.copy()
        press[2] = sim.cfg.table_height - d
        end = press + np.array([SLIDE_DIST, 0, 0])
        log = np.array(sim.run(data, [(sim.hover, press, PRESS_TIME), (press, press, 1.0),
                                      (press, end, SLIDE_TIME)], log=[]))
        slide = log[log[:, 0] == 2]
        force = slide[:, 2]
        middle = slice(int(0.1 * len(force)), int(0.9 * len(force)))  # skip start/stop transients
        avg = np.convolve(force, np.ones(win) / win, mode="valid")
        avg_mid = avg[int(0.1 * len(avg)):int(0.9 * len(avg))]
        rows.append((d, force[middle].mean(), force[middle].std(), avg_mid.std(), avg_mid.min(), avg_mid.max(),
                     float(np.mean(slide[middle, 3] == 0)), slide[:, 4].max()))
        traces[d] = (slide[:, 1] - slide[0, 1], force, avg)
    return rows, traces


def save_plots(sim, static_rows, static_traces, slide_traces, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots (pip install matplotlib to get them)")
        return
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    d_cm = [100 * r[0] for r in static_rows]
    axes[0].plot(d_cm, [r[1] for r in static_rows], "o-", label="measured (steady)")
    axes[0].plot(d_cm, [sim.k_eff * r[0] for r in static_rows], "--", label=f"K_eff * d (K_eff = {sim.k_eff:.0f} N/m)")
    axes[0].set(xlabel="commanded depth d (cm)", ylabel="normal force (N)", title="Static press")
    axes[0].legend()
    for d, (t, f) in static_traces.items():
        axes[1].plot(t, f, label=f"d = {100 * d:.1f} cm")
    axes[1].set(xlabel="time from start of press (s)", ylabel="normal force (N)", title="Press and hold")
    axes[1].legend(fontsize=7)
    win = int(AVG_WINDOW / sim.dt)
    for d, (t, f, avg) in slide_traces.items():
        line, = axes[2].plot(t, f, alpha=0.25)
        axes[2].plot(t[win - 1:], avg, color=line.get_color(), label=f"d = {100 * d:.0f} cm ({AVG_WINDOW} s avg)")
    axes[2].set(xlabel="time from start of slide (s)", ylabel="normal force (N)", title="Sliding 10 cm")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "contact_force.png", dpi=120)
    print(f"Saved plot to {(out / 'contact_force.png').resolve()}")


def main() -> None:
    sim = Sim()
    print(f"Expected steady force: F = K_eff * d with K_eff = {sim.k_eff:.0f} N/m "
          f"(controller K_z = {ImpedanceGains().k_pos[2]:.0f}, sponge = {sim.cfg.sponge_stiffness:.0f})\n")

    static_rows, static_traces = static_trials(sim)
    print("Part 1: static press")
    print(f"{'d (cm)':>6} {'F (N)':>8} {'expected':>9} {'std (N)':>8} {'overshoot':>10} "
          f"{'lost contact':>13} {'sponge comp.':>13} {'other contacts':>15}")
    for d, f, sd, ov, lost, comp, other in static_rows:
        print(f"{100 * d:>6.1f} {f:>8.2f} {sim.k_eff * d:>9.2f} {sd:>8.3f} {ov:>9.1f}% "
              f"{lost:>8d} steps {1000 * comp:>10.1f} mm {other:>15.0f}")
    forces = np.array([r[1] for r in static_rows])
    monotonic = bool(np.all(np.diff(forces) > 0))
    pressed = [r for r in static_rows if r[0] > 0]
    max_rel_err = max(abs(r[1] - sim.k_eff * r[0]) / (sim.k_eff * r[0]) for r in pressed)
    print(f"Monotonic in d: {monotonic}; max deviation from K_eff * d: {100 * max_rel_err:.1f}%\n")

    slide_rows, slide_traces = slide_trials(sim)
    print(f"Part 2: sliding {100 * SLIDE_DIST:.0f} cm in {SLIDE_TIME:.0f} s")
    print(f"{'d (cm)':>6} {'mean F':>8} {'expected':>9} {'raw std':>8} {f'{AVG_WINDOW}s-avg std':>12} "
          f"{f'{AVG_WINDOW}s-avg range':>16} {'no-contact steps':>17} {'other contacts':>15}")
    for d, mf, sd, avg_sd, lo, hi, nc, other in slide_rows:
        print(f"{100 * d:>6.1f} {mf:>8.2f} {sim.k_eff * d:>9.2f} {sd:>8.2f} {avg_sd:>12.2f} "
              f"{lo:>7.2f} - {hi:<6.2f} {100 * nc:>16.1f}% {other:>15.0f}")

    save_plots(sim, static_rows, static_traces, slide_traces, Path("outputs/step4"))


if __name__ == "__main__":
    main()
