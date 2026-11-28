"""Step 3: Cartesian impedance controller for the wiping pad.

The controller makes the tool center point (TCP) behave like a mass attached to its target pose by a
spring and a damper:

    tau = J^T (K e - D v) + tau_bias + tau_null

    e        6D pose error [position error (m); orientation error (rad)] = target - current
    v        6D TCP velocity [linear (m/s); angular (rad/s)]
    K, D     diagonal stiffness and damping matrices
    J        6 x 7 TCP Jacobian
    tau_bias Coriolis, centrifugal and gravity torques, so the arm does not sag under its own weight
    tau_null keeps the elbow near the home posture without disturbing the TCP (null-space projection)

Why this form for wiping: when the target is placed d meters below a rigid table and the arm is at
rest, the spring term is the only force left, so the pad pushes on the table with F_z = K_z * d.
The commanded depth d therefore sets the contact force through a single, configuration-independent
gain K_z. (The "operational-space" variant J^T Lambda (K e - D v) would make the static force depend
on the arm posture through the task-space inertia Lambda, so we use Lambda only to choose damping.)
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class ImpedanceGains:
    # Translational stiffness (N/m) along world x, y, z. K_z = 1000 N/m means 1 cm of depth -> 10 N.
    k_pos: tuple = (1000.0, 1000.0, 1000.0)
    # Rotational stiffness (N*m/rad) about world x, y, z; keeps the pad flat on the table.
    k_rot: tuple = (100.0, 100.0, 100.0)
    # Damping ratio; 1.0 is critical damping (fastest approach without overshoot).
    damping_ratio: float = 1.0
    # Null-space joint stiffness (N*m/rad) and damping (N*m*s/rad) toward the home posture.
    k_null: float = 10.0
    d_null: float = 2.0
    q_null: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]))


JOINT_KP = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])  # N*m/rad
JOINT_KD = np.array([50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0])        # N*m*s/rad


class ImpedanceController:
    def __init__(self, model: mujoco.MjModel, site: str = "panda/tcp",
                 gains: ImpedanceGains = ImpedanceGains()):
        self.model = model
        self.gains = gains
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        # The controller acts on the 7 arm joints only (the model may have extra degrees of freedom,
        # e.g. the compressible sponge of the wiping pad). Each motor drives one arm joint.
        self.arm_qpos = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(model.nu)])
        self.arm_dofs = np.array([model.jnt_dofadr[model.actuator_trnid[i, 0]] for i in range(model.nu)])
        self.n = len(self.arm_dofs)
        self.K = np.diag(np.concatenate([gains.k_pos, gains.k_rot]))
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._M = np.zeros((model.nv, model.nv))

    def tcp_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Current TCP position (3,) and rotation matrix (3, 3) in the world frame."""
        return data.site_xpos[self.site_id].copy(), data.site_xmat[self.site_id].reshape(3, 3).copy()

    def pose_error(self, data: mujoco.MjData, pos_des: np.ndarray, rot_des: np.ndarray) -> np.ndarray:
        """6D error [target position - current position; rotation vector from current to target]."""
        pos, rot = self.tcp_pose(data)
        e_pos = pos_des - pos
        # Orientation error as a rotation vector in the world frame: R_err = R_des R^T.
        q_err = np.zeros(4)
        mujoco.mju_mat2Quat(q_err, (rot_des @ rot.T).flatten())
        e_rot = np.zeros(3)
        mujoco.mju_quat2Vel(e_rot, q_err, 1.0)
        return np.concatenate([e_pos, e_rot])

    def compute(self, data: mujoco.MjData, pos_des: np.ndarray, rot_des: np.ndarray,
                vel_des: np.ndarray | None = None) -> np.ndarray:
        """Arm joint torques (7,) that pull the TCP toward the target pose (pos_des, rot_des)."""
        m, g, dofs = self.model, self.gains, self.arm_dofs
        mujoco.mj_jacSite(m, data, self._jacp, self._jacr, self.site_id)
        J = np.vstack([self._jacp, self._jacr])[:, dofs]
        mujoco.mj_fullM(m, data, self._M)
        M_inv = np.linalg.inv(self._M[np.ix_(dofs, dofs)])

        # Task-space inertia Lambda = (J M^-1 J^T)^-1, regularized near singular postures.
        Lambda_inv = J @ M_inv @ J.T
        Lambda = np.linalg.inv(Lambda_inv + 1e-4 * np.eye(6))

        # Damping D = 2 * zeta * sqrt(K * Lambda_ii) per axis: critical damping of each axis treated as
        # an independent mass-spring-damper with mass Lambda_ii.
        lam_diag = np.clip(np.diag(Lambda), 1e-3, None)
        D = np.diag(2.0 * g.damping_ratio * np.sqrt(np.diag(self.K) * lam_diag))

        e = self.pose_error(data, pos_des, rot_des)
        qvel = data.qvel[dofs]
        v = J @ qvel
        v_des = np.zeros(6) if vel_des is None else vel_des
        wrench = self.K @ e + D @ (v_des - v)
        tau_task = J.T @ wrench

        # Null-space posture term, projected so it does not create any TCP force.
        # Dynamically consistent pseudo-inverse: J_bar = M^-1 J^T Lambda.
        J_bar = M_inv @ J.T @ Lambda
        N = np.eye(self.n) - J.T @ J_bar.T
        tau_posture = g.k_null * (g.q_null - data.qpos[self.arm_qpos]) - g.d_null * qvel
        tau = tau_task + N @ tau_posture + data.qfrc_bias[dofs]
        return tau

    def joint_torques(self, data: mujoco.MjData, q_des: np.ndarray, qd_des: np.ndarray) -> np.ndarray:
        """Joint-space PD + gravity/Coriolis compensation, for large moves such as swinging to "park".

        Gains follow the Franka joint impedance example (stiff shoulder, softer wrist).
        """
        dofs = self.arm_dofs
        q, qd = data.qpos[self.arm_qpos], data.qvel[dofs]
        return JOINT_KP * (q_des - q) + JOINT_KD * (qd_des - qd) + data.qfrc_bias[dofs]

    def arm_q(self, data: mujoco.MjData) -> np.ndarray:
        """Current arm joint angles (7,)."""
        return data.qpos[self.arm_qpos].copy()

    def apply(self, data: mujoco.MjData, tau: np.ndarray) -> None:
        """Write torques to the motors, clipped to the torque limits."""
        lo, hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
        data.ctrl[:] = np.clip(tau, lo, hi)


def min_jerk(p0: np.ndarray, p1: np.ndarray, duration: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-jerk interpolation from p0 to p1: smooth start and stop. Returns (position, velocity)."""
    s = np.clip(t / duration, 0.0, 1.0)
    shape = 10 * s**3 - 15 * s**4 + 6 * s**5
    dshape = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration if 0.0 < t < duration else 0.0
    return p0 + shape * (p1 - p0), dshape * (p1 - p0)
