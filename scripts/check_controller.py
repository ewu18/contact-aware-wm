"""Step 3 check: the impedance controller tracks TCP targets in free space (no contact yet).

Test sequence, all with the pad pointing straight down:
  A. Hold the home pose for 1 s           -> gravity compensation works (no sagging).
  B. Move down to 5 cm above the table    -> smooth approach, no overshoot into the table.
  C. Trace a 10 cm square at that height  -> tracking error stays small while moving.

Usage:
    python scripts/check_controller.py            # run headless and print the checks
    python scripts/check_controller.py --viewer   # also watch the same motion in real time
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.controller import ImpedanceController, min_jerk  # noqa: E402
from env.scene import SceneConfig, build_spec  # noqa: E402

HOVER_HEIGHT = 0.05  # m above the table top
SQUARE_SIDE = 0.10   # m
SIDE_TIME = 1.5      # s per side of the square


def make_plan(cfg: SceneConfig, start: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """List of (phase name, start point, end point, duration) segments for the TCP target."""
    wx, wy = cfg.workspace_center_xy
    hover = np.array([wx, wy, cfg.table_height + HOVER_HEIGHT])
    h = SQUARE_SIDE / 2
    corners = [hover + np.array([dx, dy, 0]) for dx, dy in [(h, h), (h, -h), (-h, -h), (-h, h), (h, h)]]
    plan = [("A_hold", start, start, 1.0),
            ("B_descend", start, hover, 3.0),
            ("B_settle", hover, hover, 1.0),
            ("C_to_corner", hover, corners[0], 1.0)]
    for i in range(4):
        plan.append((f"C_side{i + 1}", corners[i], corners[i + 1], SIDE_TIME))
    plan.append(("C_settle", corners[-1], corners[-1], 1.0))
    return plan


def run(use_viewer: bool = False) -> None:
    cfg = SceneConfig()  # torque actuation
    model = build_spec("mujoco_menagerie", cfg).compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "panda/home"))
    mujoco.mj_forward(model, data)

    ctrl = ImpedanceController(model)
    start, rot_des = ctrl.tcp_pose(data)  # keep the home orientation (pad straight down) throughout
    plan = make_plan(cfg, start)
    torque_limit = model.actuator_ctrlrange[:, 1]

    viewer = mujoco.viewer.launch_passive(model, data) if use_viewer else None
    stats = {}
    contacts = 0
    min_tcp_height = np.inf
    for name, p0, p1, duration in plan:
        pos_err, rot_err, sat = [], [], 0.0
        n_steps = int(round(duration / model.opt.timestep))
        for k in range(n_steps):
            step_start = time.perf_counter()
            t = (k + 1) * model.opt.timestep
            pos_des, vel_des = min_jerk(p0, p1, duration, t)
            tau = ctrl.compute(data, pos_des, rot_des, np.concatenate([vel_des, np.zeros(3)]))
            sat = max(sat, float(np.max(np.abs(tau) / torque_limit)))
            ctrl.apply(data, tau)
            mujoco.mj_step(model, data)

            e = ctrl.pose_error(data, pos_des, rot_des)
            pos_err.append(np.linalg.norm(e[:3]))
            rot_err.append(np.degrees(np.linalg.norm(e[3:])))
            contacts += data.ncon
            min_tcp_height = min(min_tcp_height, ctrl.tcp_pose(data)[0][2] - cfg.table_height)
            if viewer is not None:
                if not viewer.is_running():
                    return
                viewer.sync()
                # Play in real time.
                time.sleep(max(0.0, model.opt.timestep - (time.perf_counter() - step_start)))
        stats[name] = (1000 * max(pos_err), 1000 * pos_err[-1], max(rot_err), sat)

    print(f"{'phase':<12} {'max pos err':>12} {'final pos err':>14} {'max rot err':>12} {'max |tau|/limit':>16}")
    for name, (mx, fin, rot, sat) in stats.items():
        print(f"{name:<12} {mx:>9.2f} mm {fin:>11.2f} mm {rot:>9.3f} deg {sat:>16.2f}")
    print(f"Lowest TCP height above table: {1000 * min_tcp_height:.1f} mm (target hover {1000 * HOVER_HEIGHT:.0f} mm)")
    print(f"Contacts during the whole run: {contacts} (expected 0: free-space test)")

    if viewer is not None:
        print("Close the viewer window to exit.")
        while viewer.is_running():
            ctrl.apply(data, ctrl.compute(data, corners_end(plan), rot_des))
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)
        viewer.close()


def corners_end(plan) -> np.ndarray:
    """Final TCP target of the plan, used to keep holding the arm after the sequence ends."""
    return plan[-1][2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    run(use_viewer=args.viewer)


if __name__ == "__main__":
    main()
