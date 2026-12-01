"""Video of one closed-loop episode of the spatial task, rendered from the MuJoCo simulation.

The episode is played with the loop of the evaluation (env/patch_task.run_patch_episode): one test
table, three spills, and the chosen decider: a trained model, which sees the images through the noisy
camera and its own past actions, or the oracle. Two things differ from scripts/evaluate_patch.py:

  - the physics is simulated, not looked up in the cache;
  - after every stroke the arm moves back to its home pose instead of being reset, so the motion in
    the video is continuous. A stroke then starts from a tiny residual motion instead of an exact
    reset, which can change removed fractions in the third decimal.

Frame: on the left the scene from a side camera; on the right the overhead camera (arm hidden), the
depths the decider chose for this wipe, the hidden tau map (never shown to a trained model), and the
depth, contact force and remaining stain of the moment. The stain is not a MuJoCo object: as in the
environment it is painted on the table plane, and while a stroke is under way the frame shows the
removal rule applied to the contact force and contact time accumulated so far.

Table: --table auto plays the first --search test tables with cached physics and takes one on which
the decider needs more than one wipe on the first spill and exactly one on each later spill (the
largest spread of tau among those); if there is none, the table with the largest spread of tau. The
choice and the per-table list are printed, so a table can also be picked by hand with --table K.

Usage:
    uv run --with imageio-ffmpeg python scripts/render_demo.py                    # world model D, table picked automatically
    uv run --with imageio-ffmpeg python scripts/render_demo.py --setting B --table 12 --speed 8
    uv run --with imageio-ffmpeg python scripts/render_demo.py --setting D --f-max 14
    python scripts/render_demo.py --setting oracle                                # no trained model needed

Writes runs/demo/demo_<setting>_table<K>.mp4. Encoding needs ffmpeg, either on the PATH or from the
imageio-ffmpeg package (`uv run --with imageio-ffmpeg` adds it for one run without changing the
project). Without ffmpeg the frames are saved as PNG files instead.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _objective  # noqa: E402

_objective.from_argv()        # --f-max / --lambda-force, before env.task is imported anywhere

from env import patch_task as T  # noqa: E402
from env.camera_noise import NoisyCameraEnv  # noqa: E402
from env.controller import min_jerk  # noqa: E402
from env.patch_cache import CachedPatchWipeEnv, ensure_patch_cache  # noqa: E402
from env.patch_env import PatchWipeEnv, TAU_RANGE  # noqa: E402
from env.physics_cache import DEPTH_STEP  # noqa: E402
from env.render import StainPainter  # noqa: E402
from env.scene import ROBOT_GROUP  # noqa: E402
from env.task import DEPTH_RANGE, F_MAX, LAMBDA_FORCE, N_STAINS  # noqa: E402

WORLD_MODELS = ["C", "D", "Ds", "P"]
POLICIES = {"A": ("A", "sample"), "B": ("B", "sample"), "Amed": ("A", "median"), "Bmed": ("B", "median")}
SETTINGS = list(POLICIES) + WORLD_MODELS + ["oracle"]
NAMES = {"A": "Diffusion Policy (A)", "B": "Diffusion Policy + memory (B)",
         "Amed": "Diffusion Policy, median of 8 (A)", "Bmed": "Diffusion Policy + memory, median of 8 (B)",
         "C": "World model, no memory (C)", "D": "World model + spatial memory (D)",
         "Ds": "World model + scalar memory (Ds)", "P": "Pixel world model + spatial memory (P)",
         "oracle": "Oracle (knows the hidden map)"}

# Frame layout (pixels).
SIDE_W, SIDE_H = 880, 720
PANEL = 256
CANVAS = (1440, 720)
COLUMN_X = SIDE_W + 16
# Side camera: a free camera looking at the workspace from the front right.
CAM_LOOKAT, CAM_DISTANCE, CAM_AZIMUTH, CAM_ELEVATION, CAM_FOVY = (0.45, 0.0, 0.90), 1.18, 135.0, -28.0, 38.0

INK, MUTED, BLUE, ORANGE, PAPER, LINE = (28, 28, 26), (107, 107, 103), (31, 95, 174), (180, 87, 30), (251, 251, 249), (150, 150, 145)


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = (["Inter-SemiBold.otf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["Inter-Regular.otf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class TableView:
    """Pinhole model of a rendered view, for painting the stain on the table plane (the homography of
    env/render.OverheadCamera, from a camera pose instead of a named camera)."""

    def __init__(self, pos, forward, up, fovy_deg: float, width: int, height: int, table_height: float):
        right = np.cross(forward, up)
        r_wc = np.stack([right, -np.asarray(up), forward])        # world -> camera: x right, y down, z forward
        t_wc = -r_wc @ np.asarray(pos)
        focal = 0.5 * height / np.tan(0.5 * np.radians(fovy_deg))
        k = np.array([[focal, 0.0, 0.5 * width], [0.0, focal, 0.5 * height], [0.0, 0.0, 1.0]])
        self.H = k @ np.column_stack([r_wc[:, 0], r_wc[:, 1], r_wc[:, 2] * table_height + t_wc])
        self.H_inv = np.linalg.inv(self.H)
        self.width, self.height = width, height

    def world_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        p = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], axis=-1) @ self.H.T
        return p[..., :2] / p[..., 2:3]

    def pixel_centers_on_table(self) -> np.ndarray:
        cols, rows = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        p = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ self.H_inv.T
        with np.errstate(divide="ignore", invalid="ignore"):      # pixels above the horizon see no table point
            xy = p[..., :2] / p[..., 2:3]
        return np.nan_to_num(xy, nan=1e6, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6)


class VideoWriter:
    """Pipes RGB frames to ffmpeg; without ffmpeg, saves them as PNG files next to the target."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int):
        self.path, self.count, self.proc = path, 0, None
        exe = shutil.which("ffmpeg")
        if exe is None:
            try:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                exe = None
        path.parent.mkdir(parents=True, exist_ok=True)
        if exe is None:
            self.frames_dir = path.with_suffix("")
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            print(f"ffmpeg not found: saving PNG frames to {self.frames_dir} "
                  "(run with `uv run --with imageio-ffmpeg ...` to get an .mp4)")
        else:
            self.proc = subprocess.Popen(
                [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                 "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, image: Image.Image) -> None:
        if self.proc is not None:
            self.proc.stdin.write(image.tobytes())
        else:
            image.save(self.frames_dir / f"f{self.count:05d}.png")
        self.count += 1

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg failed")


class Recorder:
    """Hooks into a PatchWipeEnv: draws a frame every few physics steps, and replaces the arm reset
    before each stroke by a move back to the home pose after it."""

    def __init__(self, env: PatchWipeEnv, writer: VideoWriter, speed: float, fps: int, setting: str):
        self.env, self.writer, self.fps, self.setting, self.speed = env, writer, fps, setting, speed
        m, d = env.model, env.data
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), SIDE_W)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), SIDE_H)
        m.vis.global_.fovy = CAM_FOVY                              # field of view of free cameras
        self.side = mujoco.Renderer(m, height=SIDE_H, width=SIDE_W)
        self.top = mujoco.Renderer(m, height=PANEL, width=PANEL)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = CAM_LOOKAT
        self.cam.distance, self.cam.azimuth, self.cam.elevation = CAM_DISTANCE, CAM_AZIMUTH, CAM_ELEVATION
        self.side.update_scene(d, camera=self.cam)
        gl = self.side.scene.camera                                # the two eyes of the rendered view
        pos, forward, up = (0.5 * (np.array(getattr(gl[0], a)) + np.array(getattr(gl[1], a))) for a in ("pos", "forward", "up"))
        h = env.scene.table_height
        self.paint_side = StainPainter(TableView(pos, forward, up, CAM_FOVY, SIDE_W, SIDE_H, h), env.field)
        cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead")
        rot = d.cam_xmat[cam_id].reshape(3, 3)
        self.paint_top = StainPainter(TableView(d.cam_xpos[cam_id], -rot[:, 2], rot[:, 1], m.cam_fovy[cam_id],
                                                PANEL, PANEL, h), env.field)
        hide = mujoco.MjvOption()
        hide.geomgroup[ROBOT_GROUP] = 0
        self.top.update_scene(d, camera="overhead", scene_option=hide)
        self.clean_top = self.top.render().copy()
        self.table_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.every = max(1, int(round(speed / fps / env.dt)))
        self.steps, self.force, self.stroke, self.depth, self.done = 0, 0.0, None, 0.0, None
        self.action = np.zeros(env.n_patches)
        self.title, self.initial, self.tau_panel = "", 1.0, None
        self.fonts = {"big": font(32, True), "mid": font(26), "small": font(20), "cell": font(22), "cellb": font(22, True)}
        # the patch grid as the overhead image shows it: far line on top, image right = world -y
        self.cell_of = {p: (p // env.n_segments, env.n_segments - 1 - p % env.n_segments) for p in range(env.n_patches)}
        self._physics = env._stroke_physics
        env._stroke_physics = self._stroke
        env._reset_arm = lambda: None                              # the arm is already at home (see return_home)
        env.on_step = self._on_step

    # ----- hooks -----
    def _stroke(self, p: int, depth: float) -> dict:
        env = self.env
        self.done = None                # env.step has applied the previous stroke's removal by now
        self.stroke, self.depth = p, depth
        phys = self._physics(p, depth)
        self.stroke = None
        self.done = (env.crops[p], env.stroke_removal(phys, env.tau_map[env.crops[p]]))
        self.return_home()
        return phys

    def _on_step(self, force: float) -> None:
        self.steps += 1
        self.force = 0.9 * self.force + 0.1 * force               # light smoothing of the readout
        if self.steps % self.every == 0:
            self.writer.write(self.frame())

    def return_home(self, move_time: float = 1.5, swing_time: float = 0.4, settle: float = 0.3) -> None:
        """After a stroke: move the pad back to the home position, then the joints onto the home posture."""
        env, m, d = self.env, self.env.model, self.env.data
        start = env.ctrl.tcp_pose(d)[0]
        for k in range(int(round(move_time / env.dt))):
            pos_des, vel_des = min_jerk(start, env.home_pos, move_time, (k + 1) * env.dt)
            env.ctrl.apply(d, env.ctrl.compute(d, pos_des, env.rot_des, np.concatenate([vel_des, np.zeros(3)])))
            mujoco.mj_step(m, d)
            self._on_step(0.0)
        q0 = env.ctrl.arm_q(d)
        for k in range(int(round((swing_time + settle) / env.dt))):
            q_des, qd_des = min_jerk(q0, env.q_home, swing_time, (k + 1) * env.dt)
            env.ctrl.apply(d, env.ctrl.joint_torques(d, q_des, qd_des))
            mujoco.mj_step(m, d)
            self._on_step(0.0)

    # ----- episode events -----
    def begin_wipe(self, ctx: dict, action: np.ndarray) -> None:
        self.done = None
        if ctx["wipe_in_stain"] == 0:
            self.initial = float(self.env.field.amount.sum())
        if self.tau_panel is None:
            self.tau_panel = self._tau_panel()
        self.action = np.asarray(action, dtype=float).reshape(-1).copy()
        self.title = f"Spill {ctx['stain_index'] + 1} of {N_STAINS} · wipe {ctx['wipe_in_stain'] + 1}"
        self.depth = 0.0
        self.hold(0.9)

    def hold(self, seconds: float) -> None:
        self.force = 0.0
        for _ in range(int(seconds * self.fps)):
            self.writer.write(self.frame())

    # ----- drawing -----
    def shown_amount(self) -> np.ndarray:
        """The stain as it would look if the current stroke stopped now."""
        env, amount = self.env, self.env.field.amount.copy()
        if self.stroke is not None:
            crop = env.crops[self.stroke]
            phys = {"force_time": env.field.force_time[crop], "contact_time": env.field.contact_time[crop]}
            amount[crop] *= 1.0 - env.stroke_removal(phys, env.tau_map[crop])
        elif self.done is not None:
            amount[self.done[0]] *= 1.0 - self.done[1]
        return amount

    def _tau_panel(self) -> Image.Image:
        from learning.patch_data import grid_to_image, patch_layout_image
        env = self.env
        tau = grid_to_image(self.paint_top, env.tau_map)
        inside = patch_layout_image(self.paint_top, env.patch_index) >= 0
        level = np.clip((tau - TAU_RANGE[0]) / (TAU_RANGE[1] - TAU_RANGE[0]), 0.0, 1.0)[..., None]
        rgb = (1 - level) * np.array([226, 234, 245.0]) + level * np.array(BLUE, dtype=float)
        rgb[~inside] = PAPER
        panel = Image.fromarray(rgb.round().astype(np.uint8))
        g = ImageDraw.Draw(panel)
        for value in np.unique(env.tau_map):
            ys, xs = np.nonzero(inside & np.isclose(tau, value))
            if len(xs):
                light = (value - TAU_RANGE[0]) / (TAU_RANGE[1] - TAU_RANGE[0]) > 0.45
                g.text((xs.mean(), ys.mean()), f"{value:.0f} N", font=self.fonts["cellb"],
                       fill=PAPER if light else INK, anchor="mm")
        return panel

    def _action_panel(self) -> Image.Image:
        env = self.env
        panel = Image.new("RGB", (PANEL, PANEL), PAPER)
        g = ImageDraw.Draw(panel)
        cw, ch = PANEL / env.n_segments, PANEL / env.n_lines
        for p, (row, col) in self.cell_of.items():
            box = [col * cw, row * ch, (col + 1) * cw - 1, (row + 1) * ch - 1]
            depth = self.action[p]
            if depth > 0:
                share = 0.25 + 0.75 * min(depth / DEPTH_RANGE[1], 1.0)
                fill = tuple(int(round((1 - share) * 251 + share * c)) for c in (232, 150, 110))
                g.rectangle(box, fill=fill, outline=LINE)
                g.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), f"{100 * depth:.1f}", font=self.fonts["cell"],
                       fill=INK, anchor="mm")
            else:
                g.rectangle(box, fill=(255, 255, 255), outline=LINE)
            if p == self.stroke:
                g.rectangle(box, outline=INK, width=4)
        return panel

    def frame(self) -> Image.Image:
        env, d, f = self.env, self.env.data, self.fonts
        amount = self.shown_amount()
        self.side.update_scene(d, camera=self.cam)
        rgb = self.side.render().copy()
        self.side.enable_segmentation_rendering()
        seg = self.side.render()
        self.side.disable_segmentation_rendering()
        on_table = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] == self.table_id)
        rgb[on_table] = self.paint_side.paint(rgb, amount)[on_table]   # the arm stays in front of the stain

        canvas = Image.new("RGB", CANVAS, PAPER)
        canvas.paste(Image.fromarray(rgb), (0, 0))
        g = ImageDraw.Draw(canvas)
        x0, x1 = COLUMN_X, COLUMN_X + PANEL + 16
        g.text((x0, 14), "Camera image (arm hidden)", font=f["small"], fill=MUTED)
        canvas.paste(Image.fromarray(self.paint_top.paint(self.clean_top, amount)), (x0, 44))
        g.text((x1, 14), "Chosen press depths (cm)", font=f["small"], fill=MUTED)
        canvas.paste(self._action_panel(), (x1, 44))
        y = 44 + PANEL + 22
        g.text((x0, y), self.title, font=f["big"], fill=INK)
        g.text((x0, y + 46), NAMES[self.setting].split(" (")[0], font=f["small"], fill=MUTED)
        g.text((x1, y + 86), "Hidden: force needed", font=f["small"], fill=MUTED)
        if self.tau_panel is not None:
            canvas.paste(self.tau_panel, (x1, y + 116))
        left = 100.0 * amount.sum() / self.initial if self.initial > 0 else 0.0
        g.text((x0, y + 112), f"press depth  {100 * self.depth:.1f} cm", font=f["mid"], fill=INK)
        g.text((x0, y + 152), f"contact force  {self.force:4.1f} N", font=f["mid"], fill=BLUE)
        g.text((x0, y + 192), f"stain left  {left:3.0f} %", font=f["mid"], fill=INK)
        g.text((x0, y + 250), f"MuJoCo, {self.speed:g}× speed", font=f["small"], fill=MUTED)
        return canvas


def make_decider(setting: str, args, device):
    """The decider of a setting, as scripts/evaluate_patch.py builds it (None for the oracle)."""
    if setting in POLICIES:
        from learning.patch_deciders import PatchPolicyDecider
        path = Path(args.wm_dir) / f"patch_policy_{POLICIES[setting][0]}" / "policy.pt"
        return PatchPolicyDecider(str(path), args.encoder, mode=POLICIES[setting][1], device=device)
    if setting == "P":
        from learning.patch_deciders import PatchPixelWorldModelDecider
        return PatchPixelWorldModelDecider(str(Path(args.wm_dir) / "patch_pixel_wm_P" / "wm.pt"), args.encoder, device)
    if setting in WORLD_MODELS:
        from learning.patch_deciders import PatchWorldModelDecider
        return PatchWorldModelDecider(str(Path(args.wm_dir) / f"patch_wm_{setting}" / "wm.pt"), args.encoder, device)
    return None


def play(env, learned, tau_seed: int, stain_seeds, noise: bool, cached_twin=None, on_decision=None) -> dict:
    """One episode. A trained decider sees the (noisy) images; the oracle decides on a cached copy of
    the table so that its search does not run in the recorded simulation."""
    if learned is not None:
        import torch
        torch.manual_seed(tau_seed)
        play_env = NoisyCameraEnv(env, np.random.default_rng([T.TEST_SEED, tau_seed])) if noise else env
        decide = learned
    else:
        play_env = env
        twin = cached_twin if cached_twin is not None else env
        oracle = T.PatchOracle(twin, "J")

        def decide(ctx: dict) -> np.ndarray:
            if twin is not env:
                twin.tau_map = env.tau_map.copy()
                twin.field.set_amount(env.field.amount.copy())
            return oracle(ctx)

    def choose(ctx: dict) -> np.ndarray:
        action = decide(ctx)
        if on_decision is not None and np.any(np.asarray(action) > 0):
            on_decision(ctx, action)
        return action

    return T.run_patch_episode(play_env, tau_seed, stain_seeds, choose)


def describe(ep: dict) -> tuple[list[int], list[float], float]:
    wipes = [sum(r["stain_index"] == k for r in ep["records"]) for k in range(N_STAINS)]
    return wipes, [float(c) for c in ep["cleaned"]], T.patch_episode_score(ep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", default="D", choices=SETTINGS)
    ap.add_argument("--table", default="auto", help="index into the test tables, or 'auto'")
    ap.add_argument("--search", type=int, default=40, help="test tables tried by --table auto")
    ap.add_argument("--speed", type=float, default=6.0, help="playback speed (simulated seconds per video second)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--wm-dir", default="runs")
    ap.add_argument("--encoder", default="runs/patch_encoder/encoder.pt")
    ap.add_argument("--out", default=None, help="default: runs/demo/demo_<setting>_table<K>.mp4")
    ap.add_argument("--no-camera-noise", action="store_true")
    ap.add_argument("--f-max", type=float, default=None, help="test-time safety limit (N); default 22")
    ap.add_argument("--lambda-force", type=float, default=None, help="test-time force price (per N); default 0.05")
    ap.add_argument("--step", type=float, default=DEPTH_STEP, help="cache grid step (m); for testing only")
    args = ap.parse_args()

    device = "cpu"
    if args.setting != "oracle":
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    learned = make_decider(args.setting, args, device)
    noise = not args.no_camera_noise
    ensure_patch_cache(args.step)
    cached = CachedPatchWipeEnv(step=args.step)
    print(f"{NAMES[args.setting]}; F_max = {F_MAX:g} N, lambda = {LAMBDA_FORCE:g} per N; device: {device}")

    if args.table == "auto":
        tables = T.test_tables(args.search)
        rows = []
        print(f"\nCached physics, first {args.search} test tables:\n{'table':>5}  {'tau (N)':<18} {'wipes':<10} {'cleaned':<18} {'score':>6}")
        for k, (tau_seed, stain_seeds) in enumerate(tables):
            wipes, cleaned, score = describe(play(cached, learned, tau_seed, stain_seeds, noise))
            taus = np.unique(cached.tau_map)
            rows.append((k, wipes, cleaned, float(taus.max() - taus.min())))
            print(f"{k:>5}  {' '.join(f'{t:.1f}' for t in taus):<18} {' '.join(map(str, wipes)):<10} "
                  f"{' '.join(f'{c:.2f}' for c in cleaned):<18} {score:>+6.2f}")
        good = [r for r in rows if r[1][0] >= 2 and all(w == 1 for w in r[1][1:]) and min(r[2]) >= 0.9]
        index = max(good or rows, key=lambda r: r[3])[0]
        print(f"\nTable {index}: " + ("more than one wipe on the first spill, one on each later spill."
                                      if good else "no table with the wanted pattern; taking the largest spread of tau."))
    else:
        index = int(args.table)
        tables = T.test_tables(index + 1)
    tau_seed, stain_seeds = tables[index]
    reference = describe(play(cached, learned, tau_seed, stain_seeds, noise))

    out = Path(args.out) if args.out else Path("runs/demo") / f"demo_{args.setting}_table{index}.mp4"
    env = PatchWipeEnv()
    writer = VideoWriter(out, CANVAS, args.fps)
    recorder = Recorder(env, writer, args.speed, args.fps, args.setting)
    t0 = time.perf_counter()
    episode = play(env, learned, tau_seed, stain_seeds, noise, cached_twin=cached, on_decision=recorder.begin_wipe)
    wipes, cleaned, score = describe(episode)
    recorder.stroke, recorder.done, recorder.depth = None, None, 0.0
    recorder.action[:] = 0.0
    recorder.title = "Wipes per spill: " + ", ".join(map(str, wipes))
    recorder.hold(2.0)
    writer.close()

    print(f"\nRendered {writer.count} frames ({writer.count / args.fps:.0f} s of video) in {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"{'':<18} {'wipes':<10} {'cleaned':<18} {'score':>6}")
    for name, (w, c, s) in (("this video", (wipes, cleaned, score)), ("cached physics", reference)):
        print(f"{name:<18} {' '.join(map(str, w)):<10} {' '.join(f'{x:.2f}' for x in c):<18} {s:>+6.2f}")
    for k, r in enumerate(episode["records"]):
        depths = r["action"][r["action"] > 0]
        print(f"  wipe {k + 1}: spill {r['stain_index'] + 1}, {len(depths)} strokes at {100 * depths.min():.1f}-{100 * depths.max():.1f} cm, "
              f"removed {r['removed_fraction']:.2f}")
    print(f"Saved {out if writer.proc is not None else writer.frames_dir}")


if __name__ == "__main__":
    main()
