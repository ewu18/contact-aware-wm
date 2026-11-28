"""Step 2 check: build the wiping scene, settle the arm in the "home" and "park" poses, and save images.

Usage:
    python scripts/check_scene.py                 # print checks and save images to outputs/step2/
    python scripts/check_scene.py --viewer        # also open the interactive viewer
"""
import argparse
import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.scene import SceneConfig, build_spec  # noqa: E402


def settle(model: mujoco.MjModel, data: mujoco.MjData, key_name: str, seconds: float = 1.0) -> None:
    """Reset to a keyframe, hold it with the position actuators, and simulate until the arm is still."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    data.ctrl[:] = model.key_ctrl[key_id]
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--menagerie", default="mujoco_menagerie")
    parser.add_argument("--out", default="outputs/step2")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    # The step 2 check holds poses with the original position servos, not the torque controller.
    cfg = SceneConfig(actuation="position")
    model = build_spec(args.menagerie, cfg).compile()
    data = mujoco.MjData(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=480, width=480)

    # A free camera looking at the whole scene from the front-left.
    free_cam = mujoco.MjvCamera()
    free_cam.lookat[:] = [0.4, 0.0, cfg.table_height]
    free_cam.distance, free_cam.azimuth, free_cam.elevation = 2.2, 140, -25

    for key in ["panda/home", "park"]:
        settle(model, data, key)
        tcp = data.site("panda/tcp")
        tcp_down = tcp.xmat.reshape(3, 3)[:, 2] @ np.array([0, 0, -1])
        print(f"[{key}] TCP position = {np.round(tcp.xpos, 3)}, "
              f"TCP height above table = {tcp.xpos[2] - cfg.table_height:.3f} m, "
              f"pad facing down (1 = straight down) = {tcp_down:.3f}, contacts = {data.ncon}")

        tag = key.split("/")[-1]
        renderer.update_scene(data, camera="overhead")
        Image.fromarray(renderer.render()).save(out / f"overhead_{tag}.png")
        renderer.update_scene(data, camera=free_cam)
        Image.fromarray(renderer.render()).save(out / f"scene_{tag}.png")

    renderer.close()
    half_view = cfg.camera_height * np.tan(np.radians(cfg.camera_fovy / 2))
    print(f"Overhead camera sees +/-{half_view:.3f} m around the workspace center "
          f"(stain workspace is +/-{cfg.workspace_half_size:.3f} m)")
    print(f"Saved images to {out.resolve()}")

    if args.viewer:
        settle(model, data, "panda/home")
        mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
