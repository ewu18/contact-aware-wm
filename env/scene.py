"""Step 2: build the wiping scene (table, wiping pad, fixed overhead camera) around the Franka Panda.

The scene is built in Python with MjSpec instead of a hand-written XML file, so that later steps can
change parameters (table height, pad size, camera) and swap the actuators without editing XML.

World frame: z points up, the robot base sits at the origin of its pedestal, and the table is in
front of the robot along +x. All lengths are in meters.
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco


@dataclass
class SceneConfig:
    # Table: top surface at z = table_height; wiping happens on this surface.
    table_height: float = 0.75
    table_center_xy: tuple = (0.60, 0.0)
    table_half_size_xy: tuple = (0.30, 0.40)
    # Region of the table top that the overhead camera sees and where stains will be placed (step 5).
    workspace_center_xy: tuple = (0.55, 0.0)
    workspace_half_size: float = 0.15
    # Wiping pad: a flat disk under a short shaft, mounted on the Panda flange.
    pad_radius: float = 0.03
    pad_half_thickness: float = 0.005
    shaft_radius: float = 0.012
    shaft_half_length: float = 0.03
    # The disk sits on a compressible "sponge" (a spring-damper slide joint along the tool axis).
    # Without it, friction while sliding makes a rigid pad hop on the table (see step 4 notes):
    # the arm's inertia couples the backward friction force into an upward acceleration of the pad.
    sponge_stiffness: float = 3000.0   # N/m
    sponge_damping: float = 60.0       # N*s/m
    sponge_travel: float = 0.02        # m, maximum compression
    pad_mass: float = 0.05             # kg, mass of the disk below the sponge
    pad_friction: float = 0.5          # sliding friction coefficient between pad and table
    # Overhead camera: height above the table top and vertical field of view (degrees).
    # The camera sits high with a narrow field of view, so the image is close to a top-down orthographic view
    # and the arm stays below the camera while wiping.
    camera_height: float = 0.90
    camera_fovy: float = 25.0
    # Actuation: "torque" (motors, used by the impedance controller from step 3 on) or "position"
    # (the original Menagerie joint position servos, used only by the step 2 scene check).
    actuation: str = "torque"


def build_spec(menagerie_dir: str | Path, cfg: SceneConfig = SceneConfig()) -> mujoco.MjSpec:
    """Return an MjSpec of the full scene. Call spec.compile() to get an MjModel."""
    panda_path = Path(menagerie_dir) / "franka_emika_panda" / "panda_nohand.xml"
    panda = mujoco.MjSpec.from_file(str(panda_path))
    _add_pad(panda, cfg)
    if cfg.actuation == "torque":
        _convert_to_torque(panda)
    elif cfg.actuation != "position":
        raise ValueError(f"Unknown actuation: {cfg.actuation}")
    # Read the home pose before attaching; attaching moves keyframes into the parent spec.
    # The keyframe lists the 7 arm joints; append the sponge joint (uncompressed = 0).
    home_qpos = list(panda.key("home").qpos)[:7] + [0.0]
    panda.key("home").qpos = home_qpos
    home_ctrl = list(panda.key("home").ctrl)

    spec = mujoco.MjSpec()
    spec.modelname = "wipe_scene"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 10  # same value as the Menagerie Panda model
    # Elliptic friction cones model sliding friction more accurately than the default pyramidal cones.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    _add_visuals(spec)

    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor")
    # Shadows are turned off: images are taken with the arm parked, and shadow maps add aliasing artifacts.
    world.add_light(pos=[0.5, 0, 2.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[0.4, 0.4, 0.4], castshadow=False)

    # Pedestal under the robot so that the robot base is level with the table top.
    h = cfg.table_height
    world.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0, 0, h / 2], size=[0.12, 0.12, h / 2], rgba=[0.3, 0.3, 0.3, 1])

    # Table: a static box whose top face is the wiping surface.
    tx, ty = cfg.table_center_xy
    hx, hy = cfg.table_half_size_xy
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[tx, ty, h / 2], size=[hx, hy, h / 2], material="table",
                   friction=[cfg.pad_friction, 0.005, 0.0001])

    # Fixed overhead camera looking straight down at the workspace.
    # A MuJoCo camera looks along its own -z axis; with xyaxes below, image right = world -y and
    # image up = world +x, so the robot base appears at the bottom of the image.
    wx, wy = cfg.workspace_center_xy
    world.add_camera(name="overhead", pos=[wx, wy, h + cfg.camera_height],
                     xyaxes=[0, -1, 0, 1, 0, 0], fovy=cfg.camera_fovy)

    # A site at the workspace center on the table surface, for reference in later steps.
    world.add_site(name="workspace_center", pos=[wx, wy, h], size=[0.005, 0.005, 0.005],
                   rgba=[1, 0, 0, 1], group=4)

    # Mount the robot on the pedestal.
    mount = world.add_frame(pos=[0, 0, h])
    spec.attach(panda, frame=mount, prefix="panda/")

    # Parking pose: the "home" pose with joint 1 rotated by 90 degrees, so the arm is swung to the side
    # and out of the overhead camera view when the before/after images are taken (step 6).
    park = home_qpos.copy()
    park[0] = PARK_JOINT1
    park_ctrl = park[:7] if cfg.actuation == "position" else home_ctrl  # zeros in torque mode
    spec.add_key(name="park", qpos=park, ctrl=park_ctrl)
    return spec


# Visual geom group of the robot: the Menagerie Panda puts its visual meshes in group 2, and the wiping
# tool uses the same group. Rendering with this group switched off hides the whole robot (step 7).
# Geom groups only affect rendering, not collisions.
ROBOT_GROUP = 2

# Joint 1 angle (radians) of the parking pose; +90 degrees swings the arm toward +y.
PARK_JOINT1 = 1.5708


def _convert_to_torque(panda: mujoco.MjSpec) -> None:
    """Replace the Menagerie joint position servos with direct joint torque motors.

    The control input of each actuator becomes the joint torque in N*m, clipped to the Panda torque
    limits already stored in the model (87 N*m for joints 1-4, 12 N*m for joints 5-7).
    """
    for act in panda.actuators:
        limit = float(act.forcerange[1])
        act.set_to_motor()
        act.ctrlrange = [-limit, limit]
    panda.key("home").ctrl = [0.0] * len(panda.actuators)


def _add_pad(panda: mujoco.MjSpec, cfg: SceneConfig) -> None:
    """Replace the gripper with a wiping pad on the flange ("attachment" body of panda_nohand.xml).

    Bodies (the tool z axis points from the flange toward the table):
      tool   rigid shaft fixed to the flange; carries the TCP site that the controller tracks
      sponge the disk, on a slide joint along the tool axis; pushing on the table compresses it
    With the sponge, pressing the TCP target d below the table gives a steady normal force
    F = K_eff * d, where 1 / K_eff = 1 / K_z (controller) + 1 / sponge_stiffness.
    """
    flange = panda.body("attachment")
    shaft_len = 2 * cfg.shaft_half_length
    pad_len = 2 * cfg.pad_half_thickness
    tool = flange.add_body(name="tool")
    tool.add_geom(name="pad_shaft", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=[0, 0, cfg.shaft_half_length], size=[cfg.shaft_radius, cfg.shaft_half_length, 0],
                  rgba=[0.2, 0.2, 0.2, 1], mass=0.1, group=ROBOT_GROUP)
    # Tool center point (TCP): center of the uncompressed pad's contact face. The controller tracks it.
    tool.add_site(name="tcp", pos=[0, 0, shaft_len + pad_len], size=[0.004, 0.004, 0.004],
                  rgba=[1, 1, 0, 1], group=4)

    sponge = tool.add_body(name="sponge")
    # Joint position 0 = uncompressed (resting on the upper limit); negative = compressed toward the flange.
    sponge.add_joint(name="sponge", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                     stiffness=cfg.sponge_stiffness, damping=cfg.sponge_damping,
                     range=[-cfg.sponge_travel, 0.0])
    sponge.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0, 0, shaft_len + cfg.pad_half_thickness],
                    size=[cfg.pad_radius, cfg.pad_half_thickness, 0],
                    rgba=[0.15, 0.45, 0.85, 1], mass=cfg.pad_mass,
                    friction=[cfg.pad_friction, 0.005, 0.0001], group=ROBOT_GROUP)


def _add_visuals(spec: mujoco.MjSpec) -> None:
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=3072)
    spec.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                     width=300, height=300)
    floor = spec.add_material(name="floor", texrepeat=[5, 5], texuniform=True, reflectance=0.2)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    # Plain light table top so that stains (step 6) are easy to see.
    spec.add_material(name="table", rgba=[0.80, 0.78, 0.74, 1], specular=0.0)
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0, 0, 0]
