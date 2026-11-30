"""Step 7: the wiping environment. One action = one full zig-zag wipe of the workspace at depth d.

    env = WipeEnv()
    image = env.reset(tau=10.0, stain_seed=0)       # 128 x 128 RGB overhead image of the stained table
    image, info = env.step(depth=0.015)             # wipe everything at d = 1.5 cm, image afterwards

What happens in step(depth):
  1. The arm starts at the "home" pose above the workspace (every action starts from the same arm state,
     so actions are independent of each other except through the stain).
  2. It moves to 2 cm above the first point of the zig-zag path, presses the TCP target `depth` below the
     table, and follows the path at that depth, then lifts off.
  3. Every simulation step with the pad on the table feeds the stain removal rule (step 5).
  4. The removal rule is applied, and a new overhead image is rendered with the robot hidden. Hiding the
     robot in the renderer is equivalent to moving it out of view for the photo, but costs no
     simulation time. (env.render.robot_pixels confirms that the hidden robot leaves 0 pixels.)

Optional physical parking (WipeConfig.physical_park = True), for demos and for verifying the shortcut:
the arm state carries over between actions; each action starts with the arm parked, swings to "home"
in joint space, wipes, returns to "home", swings back to "park", and the photo is taken with the robot
visible (asserting that it covers 0 pixels). Images are identical to the default mode; the wipe can
differ very slightly because the arm arrives at "home" with a tiny residual motion instead of an exact
reset.

The zig-zag path covers the whole region where stains can be: stains stay at least one pad radius away
from the workspace border, and the pad center runs over the workspace inset by one pad radius in
straight lines along y, stepping along x between lines.

Privileged quantities in `info` (tau, forces, stain amounts) are for supervision and evaluation only.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from env.contact import PadTableContact
from env.controller import ImpedanceController, min_jerk
from env.render import OverheadCamera, StainPainter, robot_pixels
from env.scene import ROBOT_GROUP, SceneConfig, build_spec
from env.stain import StainConfig, StainField, random_stain


@dataclass
class WipeConfig:
    image_size: int = 128
    hover: float = 0.02            # m above the table before pressing and after lifting
    approach_time: float = 2.5     # s from home to the hover point
    press_time: float = 1.0        # s from hover to the commanded depth
    n_lines: int = 6               # wiping lines along y
    line_time: float = 8.0         # s per line
    step_time: float = 1.5         # s to move to the next line (pad stays pressed)
    lift_time: float = 0.5         # s
    force_window: float = 0.5      # s, moving-average window for the safety check on the force
    physical_park: bool = False    # True: really move the arm to "park" for every photo (see module doc)
    park_time: float = 2.5         # s for each joint-space swing between "park" and "home"
    return_time: float = 2.0       # s from the final hover point back to "home"


def zigzag_waypoints(scene: SceneConfig, n_lines: int) -> list[np.ndarray]:
    """Pad-center waypoints (x, y) of the zig-zag over the stain region."""
    wx, wy = scene.workspace_center_xy
    reach = scene.workspace_half_size - scene.pad_radius   # pad center range: covers the stain region
    xs = np.linspace(wx + reach, wx - reach, n_lines)       # far line first, then toward the robot
    pts = []
    for k, x in enumerate(xs):
        ys = (wy - reach, wy + reach) if k % 2 == 0 else (wy + reach, wy - reach)
        pts += [np.array([x, ys[0]]), np.array([x, ys[1]])]
    return pts


class WipeEnv:
    def __init__(self, scene: SceneConfig = SceneConfig(), stain_cfg: StainConfig = StainConfig(),
                 cfg: WipeConfig = WipeConfig(), menagerie_dir: str = "mujoco_menagerie"):
        self.scene, self.stain_cfg, self.cfg = scene, stain_cfg, cfg
        self.model = build_spec(menagerie_dir, scene).compile()
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.ctrl = ImpedanceController(self.model)
        self.contact = PadTableContact(self.model)
        self.pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "panda/pad")
        self.home_key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "panda/home")
        self.park_key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "park")

        self.field = StainField(scene.workspace_center_xy, scene.workspace_half_size, scene.pad_radius, stain_cfg)
        self._reset_arm()
        self.home_pos, self.rot_des = self.ctrl.tcp_pose(self.data)
        self.camera = OverheadCamera(self.model, self.data, scene.table_height, cfg.image_size, cfg.image_size)
        self.painter = StainPainter(self.camera, self.field)
        self.renderer = mujoco.Renderer(self.model, height=cfg.image_size, width=cfg.image_size)
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[ROBOT_GROUP] = 0  # hide the robot in the overhead images
        self._clean_table = None
        self.waypoints = zigzag_waypoints(scene, cfg.n_lines)
        self.tau = stain_cfg.tau
        self.q_home = self.ctrl.arm_q(self.data)
        self.q_park = self.model.key_qpos[self.park_key][self.ctrl.arm_qpos].copy()
        self.on_step = None   # optional callback(force) after every physics step of a wipe (visualization)

    # ----- public API -----
    def reset(self, tau: float, stain_seed: int | None = None, amount: np.ndarray | None = None) -> np.ndarray:
        """New table: hidden threshold tau (N) and a stain (random from stain_seed, or given amounts)."""
        self.tau = float(tau)
        if self.cfg.physical_park:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.park_key)
            mujoco.mj_forward(self.model, self.data)
        return self.new_stain(stain_seed, amount)

    def new_stain(self, stain_seed: int | None = None, amount: np.ndarray | None = None) -> np.ndarray:
        """A new stain on the SAME table (tau unchanged), replacing whatever is left of the old one."""
        if amount is None:
            margin = int(np.ceil(self.scene.pad_radius / self.stain_cfg.resolution))
            amount = random_stain(self.field.n, np.random.default_rng(stain_seed), margin_cells=margin)
        self.field.set_amount(amount)
        self.field.reset_accumulators()
        return self.render()

    def step(self, depth: float) -> tuple[np.ndarray, dict]:
        """One zig-zag wipe at commanded depth (m below the table). Returns the new image and info."""
        amount_before = self.field.amount.copy()
        phys = self._simulate(depth)  # fills the stain field's force and contact-time accumulators

        f_bar = self.field.pass_average_force()
        contact_time = self.field.contact_time.copy()
        stained = amount_before > 0.01
        coverage = float(np.mean(contact_time[stained] > 0)) if stained.any() else 1.0
        stats = self.field.apply_removal(tau=self.tau)
        before_total = amount_before.sum()
        info = {
            "depth": float(depth),
            "tau": self.tau,
            "removed_fraction": stats["removed_fraction"],      # of the stain present before this action
            "remaining_stain": float(self.field.amount.sum() / before_total) if before_total > 0 else 0.0,
            "stain_coverage": coverage,                          # fraction of stained cells the pad touched
            "mean_force": float(np.nanmean(f_bar[stained])) if stained.any() else 0.0,  # pass-averaged, on the stain
            "max_avg_force": phys["max_avg_force"],              # max 0.5 s moving average (safety)
            "other_contacts": phys["other_contacts"],
            "sim_time": phys["sim_time"],
            "contact_time": contact_time,                        # s per cell, for coverage plots
            "pass_force": f_bar,                                 # N per cell (NaN = not touched); tau-independent
            "amount_before": amount_before,
            "amount_after": self.field.amount.copy(),
        }
        return self.render(), info

    def _simulate(self, depth: float) -> dict:
        """The physical part of a wipe: run MuJoCo, accumulate force * dt and dt in the stain field.

        Without physical parking, everything this produces depends on the depth only (the arm starts
        from the same reset state and follows the same path; the stain and tau never enter the
        physics), which is what env/physics_cache.py relies on.
        """
        c, z_table = self.cfg, self.scene.table_height
        if c.physical_park:
            self._swing(self.q_park, self.q_home, c.park_time)  # park -> home in joint space
        else:
            self._reset_arm()
        start_pos = self.ctrl.tcp_pose(self.data)[0]
        pts = [np.array([p[0], p[1], z_table - depth]) for p in self.waypoints]
        start_hover = pts[0] + np.array([0, 0, depth + c.hover])
        end_hover = pts[-1] + np.array([0, 0, depth + c.hover])
        segments = [(start_pos, start_hover, c.approach_time),
                    (start_hover, pts[0], c.press_time)]
        for k in range(len(pts) - 1):
            segments.append((pts[k], pts[k + 1], c.line_time if k % 2 == 0 else c.step_time))
        segments.append((pts[-1], end_hover, c.lift_time))
        if c.physical_park:
            segments.append((end_hover, self.home_pos, c.return_time))
        forces, other = self._run(segments)
        if c.physical_park:
            self._swing(self.ctrl.arm_q(self.data), self.q_park, c.park_time)  # home -> park
        win = int(c.force_window / self.dt)
        f_avg = np.convolve(forces, np.ones(win) / win, mode="valid")
        return {"max_avg_force": float(f_avg.max()) if len(f_avg) else 0.0,
                "other_contacts": int(other),
                "sim_time": float(len(forces) * self.dt)}

    def render(self) -> np.ndarray:
        """Overhead RGB image (H, W, 3) uint8 of the table with the current stain; robot out of view."""
        if self.cfg.physical_park:  # render the real scene with the robot visible (and parked)
            n_robot = robot_pixels(self.model, self.data, self.renderer)
            assert n_robot == 0, f"robot visible in the photo ({n_robot} pixels)"
            self.renderer.update_scene(self.data, camera="overhead")
            return self.painter.paint(self.renderer.render(), self.field.amount)
        if self._clean_table is None:  # the table looks the same every time, so render it once
            self.renderer.update_scene(self.data, camera="overhead", scene_option=self.scene_option)
            self._clean_table = self.renderer.render().copy()
        return self.painter.paint(self._clean_table, self.field.amount)

    def close(self) -> None:
        self.renderer.close()

    # ----- internals -----
    def _reset_arm(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key)
        mujoco.mj_forward(self.model, self.data)

    def _swing(self, q0: np.ndarray, q1: np.ndarray, duration: float, settle: float = 0.5) -> None:
        """Joint-space min-jerk move from q0 to q1, then hold q1 for `settle` seconds."""
        n = int(round((duration + settle) / self.dt))
        for k in range(n):
            q_des, qd_des = min_jerk(q0, q1, duration, (k + 1) * self.dt)
            self.ctrl.apply(self.data, self.ctrl.joint_torques(self.data, q_des, qd_des))
            mujoco.mj_step(self.model, self.data)

    def _run(self, segments) -> tuple[np.ndarray, int]:
        """Follow TCP target segments; feed the stain rule; return per-step force and other-contact count."""
        m, d = self.model, self.data
        table_z, half_t, gap = self.scene.table_height, self.scene.pad_half_thickness, self.stain_cfg.contact_gap
        forces, other = [], 0
        on_table_started = False
        for p0, p1, duration in segments:
            n = int(round(duration / self.dt))
            for k in range(n):
                pos_des, vel_des = min_jerk(p0, p1, duration, (k + 1) * self.dt)
                vel_des = vel_des * np.array([1.0, 1.0, 0.0])  # no vertical feedforward (step 4)
                tau = self.ctrl.compute(d, pos_des, self.rot_des, np.concatenate([vel_des, np.zeros(3)]))
                self.ctrl.apply(d, tau)
                mujoco.mj_step(m, d)
                force, _, _ = self.contact.read(d)
                other += self.contact.other_contacts(d)
                pad_pos = d.geom_xpos[self.pad_id]
                if pad_pos[2] - half_t - table_z < gap:
                    self.field.accumulate(pad_pos[:2], force, self.dt)
                    on_table_started = True
                if on_table_started:
                    forces.append(force)
                if self.on_step is not None:
                    self.on_step(force)
        return np.array(forces), other
