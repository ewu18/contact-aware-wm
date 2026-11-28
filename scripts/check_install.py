"""Step 1 sanity check: load the Franka Panda scene, step the physics, and render one image offscreen."""
import sys

import mujoco
from PIL import Image


def main(scene_path: str) -> None:
    print(f"MuJoCo version: {mujoco.__version__}")
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    print(f"Joints (nq): {model.nq}, actuators (nu): {model.nu}, timestep: {model.opt.timestep} s")

    # Start from the "home" keyframe so the arm holds a sensible pose.
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.ctrl[:] = model.key_ctrl[0]

    # Simulate 1 second of physics.
    n_steps = int(1.0 / model.opt.timestep)
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
    print(f"Simulated {n_steps} steps, sim time = {data.time:.3f} s")

    # Render one frame offscreen and save it.
    renderer = mujoco.Renderer(model, height=480, width=640)
    renderer.update_scene(data)
    rgb = renderer.render()
    renderer.close()
    Image.fromarray(rgb).save("check_render.png")
    print("Saved check_render.png")


if __name__ == "__main__":
    main(sys.argv[1])
