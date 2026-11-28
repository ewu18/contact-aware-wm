"""Step 6: overhead camera model and stain overlay.

The stain is not a MuJoCo object. We render the table with the arm parked out of view, then paint the
stain grid onto the image. To know which image pixel shows which table point, we use the camera's
pinhole model. Because the table top is a plane, the map from table coordinates (x, y) to pixel
coordinates (u, v) is a homography: a 3 x 3 matrix H with [u, v, 1]^T ~ H [x, y, 1]^T.

Pixel convention: u runs right and v runs down; pixel (col, row) covers [col, col + 1) x [row, row + 1),
so its center is at (col + 0.5, row + 0.5).
"""
import mujoco
import numpy as np

from env.stain import StainField

# Stain appearance: a brown color blended over the table, alpha * amount opaque.
STAIN_RGB = np.array([92.0, 58.0, 30.0])
STAIN_ALPHA = 0.85


class OverheadCamera:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, table_height: float,
                 width: int, height: int, camera: str = "overhead"):
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        mujoco.mj_kinematics(model, data)  # make sure cam_xpos / cam_xmat are up to date
        self.width, self.height = width, height
        self.pos = data.cam_xpos[cam_id].copy()
        self.rot = data.cam_xmat[cam_id].reshape(3, 3).copy()  # columns: camera x, y, z axes in world
        fovy = np.radians(model.cam_fovy[cam_id])
        self.focal = 0.5 * height / np.tan(0.5 * fovy)  # pixels (square pixels)
        # Intrinsics. MuJoCo cameras look along -z with +y up in the image, so flip y and z.
        self.K = np.array([[self.focal, 0.0, 0.5 * width],
                           [0.0, self.focal, 0.5 * height],
                           [0.0, 0.0, 1.0]])
        flip = np.diag([1.0, -1.0, -1.0])
        R_wc = flip @ self.rot.T               # world -> camera (OpenCV-style: x right, y down, z forward)
        t_wc = -R_wc @ self.pos
        # Homography for points on the plane z = table_height: [u v 1] ~ K [r1 r2 (r3 * h + t)] [x y 1].
        self.H = self.K @ np.column_stack([R_wc[:, 0], R_wc[:, 1], R_wc[:, 2] * table_height + t_wc])
        self.H_inv = np.linalg.inv(self.H)

    def pixel_size_on_table(self) -> float:
        """Approximate size (m) of one pixel on the table, measured at the image center."""
        a, b = self.pixel_to_world(np.array([[0.5 * self.width, 0.5 * self.height],
                                             [0.5 * self.width + 1.0, 0.5 * self.height]]))
        return float(np.linalg.norm(b - a))

    def world_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        """Table points (..., 2) -> pixel coordinates (..., 2) as (u, v)."""
        xy = np.asarray(xy, dtype=float)
        p = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], axis=-1) @ self.H.T
        return p[..., :2] / p[..., 2:3]

    def pixel_to_world(self, uv: np.ndarray) -> np.ndarray:
        """Pixel coordinates (..., 2) -> table points (..., 2)."""
        uv = np.asarray(uv, dtype=float)
        p = np.concatenate([uv, np.ones(uv.shape[:-1] + (1,))], axis=-1) @ self.H_inv.T
        return p[..., :2] / p[..., 2:3]

    def pixel_centers_on_table(self) -> np.ndarray:
        """Table point seen at the center of every pixel, shape (height, width, 2)."""
        cols, rows = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        return self.pixel_to_world(np.stack([cols, rows], axis=-1))


class StainPainter:
    """Paints a StainField onto overhead images. The pixel -> grid lookup is computed once."""

    def __init__(self, camera: OverheadCamera, field: StainField):
        xy = camera.pixel_centers_on_table()
        # Continuous grid coordinates of every pixel center (cell (i, j) center is at i + 0.5, j + 0.5).
        gi = (xy[..., 0] - field.origin[0]) / field.res - 0.5
        gj = (xy[..., 1] - field.origin[1]) / field.res - 0.5
        self.i0 = np.floor(gi).astype(int)
        self.j0 = np.floor(gj).astype(int)
        self.fi = gi - self.i0
        self.fj = gj - self.j0
        self.n = field.n

    def sample(self, amount: np.ndarray) -> np.ndarray:
        """Bilinearly sample the stain grid at every pixel center; 0 outside the grid. Shape (H, W)."""
        padded = np.pad(amount, 1)  # zero border, so pixels just outside the grid fade to 0
        i0, j0 = np.clip(self.i0 + 1, 0, self.n), np.clip(self.j0 + 1, 0, self.n)
        i1, j1 = np.clip(i0 + 1, 0, self.n + 1), np.clip(j0 + 1, 0, self.n + 1)
        fi, fj = self.fi, self.fj
        out = ((1 - fi) * (1 - fj) * padded[i0, j0] + fi * (1 - fj) * padded[i1, j0]
               + (1 - fi) * fj * padded[i0, j1] + fi * fj * padded[i1, j1])
        outside = (self.i0 < -1) | (self.i0 > self.n - 1) | (self.j0 < -1) | (self.j0 > self.n - 1)
        out[outside] = 0.0
        return out

    def paint(self, rgb: np.ndarray, amount: np.ndarray) -> np.ndarray:
        """Blend the stain color over a rendered image: pixel = (1 - a) * pixel + a * stain, a = alpha * s."""
        a = (STAIN_ALPHA * self.sample(amount))[..., None]
        return np.clip((1 - a) * rgb.astype(float) + a * STAIN_RGB, 0, 255).round().astype(np.uint8)


def robot_pixels(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer,
                 camera: str = "overhead") -> int:
    """Number of overhead-image pixels that show any part of the robot (should be 0 when parked)."""
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=camera)
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    ids, types = seg[..., 0], seg[..., 1]
    geom_pixels = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    robot_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda/link0")
    body_of_geom = model.geom_bodyid[ids[geom_pixels]]
    # A geom belongs to the robot if its body is panda/link0 or a descendant of it.
    is_robot = np.zeros(model.nbody, dtype=bool)
    for b in range(model.nbody):
        k = b
        while k > 0 and k != robot_root:
            k = model.body_parentid[k]
        is_robot[b] = k == robot_root
    return int(is_robot[body_of_geom].sum())
