"""Step 4: read the contact force between the wiping pad and the table.

This is privileged simulator information. The environment uses it to compute stain removal (step 5)
and for checks, but the learned models never observe it.
"""
import mujoco
import numpy as np


class PadTableContact:
    def __init__(self, model: mujoco.MjModel, pad_geom: str = "panda/pad", table_geom: str = "table"):
        self.model = model
        self.pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad_geom)
        self.table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, table_geom)
        self._wrench = np.zeros(6)

    def read(self, data: mujoco.MjData) -> tuple[float, np.ndarray, int]:
        """Return (total normal force in N, world-frame force on the pad (3,), number of contact points).

        MuJoCo reports each contact force in the contact frame, whose first axis is the contact normal.
        Summing the normal components over all pad-table contact points gives the total pressing force.
        """
        normal_total = 0.0
        force_world = np.zeros(3)
        n_points = 0
        for i in range(data.ncon):
            con = data.contact[i]
            pair = {con.geom1, con.geom2}
            if pair != {self.pad_id, self.table_id}:
                continue
            mujoco.mj_contactForce(self.model, data, i, self._wrench)
            frame = con.frame.reshape(3, 3)  # rows: normal, tangent 1, tangent 2 (world frame)
            f_world = frame.T @ self._wrench[:3]
            # The contact normal points from geom1 to geom2; flip so the result is the force on the pad.
            if con.geom1 == self.pad_id:
                f_world = -f_world
            force_world += f_world
            normal_total += self._wrench[0]
            n_points += 1
        return normal_total, force_world, n_points

    def other_contacts(self, data: mujoco.MjData) -> int:
        """Number of contacts that are not pad-table (e.g. the arm hitting the table). Should stay 0."""
        count = 0
        for i in range(data.ncon):
            con = data.contact[i]
            if {con.geom1, con.geom2} != {self.pad_id, self.table_id}:
                count += 1
        return count
