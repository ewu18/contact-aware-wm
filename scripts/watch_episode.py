"""Watch one evaluation episode in MuJoCo: a video file, or the interactive viewer.

The stain is normally painted onto the overhead camera image only (env/render.py), so it is not part of
the 3D scene. Here it is drawn into the 3D view as thin squares on the table top (one per 3 x 3 stain
cells, darker = more stain), so the robot can be seen wiping it.

During a wipe the stain is shown as it is being removed: every cell the pad has passed shows the removal
rule applied to the force it has received so far (StainField.preview_amount). A cell's outcome is fixed
once the pad has left it for good, so this matches the state after the wipe cell by cell. (The overhead
camera photo, which is what the models see, is taken only after the whole wipe.)

Video (default): one MP4 per setting, the 3D view of the robot on the left; on the right the overhead
camera image (what the models see, before noise) and the numbers: hidden tau, stain, commanded depth,
live contact force, removed fraction.

Viewer (--viewer): the interactive MuJoCo viewer, live (sped up by --speed); the numbers are printed in
the terminal.

The episode is the same as in scripts/evaluate.py for the same table and setting: same test table
(TEST_SEED order), same camera-noise seed, same policy-sampling seed, and the same objective if --f-max
or --lambda-force is given.

Usage:
    python scripts/watch_episode.py --list-tables 20                  # tau of the first 20 test tables
    python scripts/watch_episode.py --table 3 --settings D B C        # one video per setting
    python scripts/watch_episode.py --table 3 --settings D --viewer   # live viewer
    python scripts/watch_episode.py --table 3 --settings D B --f-max 16 --out runs/videos_fmax16
Needs imageio and imageio-ffmpeg for videos (pip install imageio imageio-ffmpeg).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _objective  # noqa: E402

_objective.from_argv()        # before env.task is imported anywhere
import mujoco  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from env.camera_noise import NoisyCameraEnv  # noqa: E402
from env.dataset import run_episode  # noqa: E402
from env.render import STAIN_ALPHA, STAIN_RGB  # noqa: E402
from env.task import F_MAX, LAMBDA_FORCE, TAU_RANGE, episode_score, oracle_depth  # noqa: E402
from env.wipe_env import WipeEnv  # noqa: E402

TEST_SEED = 20261129          # same as scripts/evaluate.py
DESCRIPTIONS = {
    "A": "Diffusion Policy, no history (one sample)", "B": "Diffusion Policy + history (one sample)",
    "Amean": "Diffusion Policy, no history (mean of 16)", "Bmean": "Diffusion Policy + history (mean of 16)",
    "C": "World model + planner, no history", "D": "World model + history + planner (outcome head)",
    "Ddec": "World model + history + planner (decoded latent)", "E": "Oracle demonstrator (knows tau)",
    "F": "Greedy oracle (knows tau, maximizes J)", "G": "Probe-and-deepen rule",
    "H": "Deepest safe wipe", "I": "Bayes-greedy reference",
}


def test_tables(n: int) -> list[tuple[float, list[int]]]:
    rng = np.random.default_rng(TEST_SEED)
    return [(float(rng.uniform(*TAU_RANGE)), [int(x) for x in rng.integers(0, 2**31 - 1, 3)]) for _ in range(n)]


def make_decider(setting: str, tau: float, runs: str, encoder: str):
    from learning import deciders as D
    if setting in ("C", "D", "Ddec"):
        return D.WorldModelDecider(str(Path(runs) / f"wm_{setting[0]}" / "wm.pt"), encoder,
                                   planner="decode" if setting == "Ddec" else None)
    if setting in ("A", "B", "Amean", "Bmean"):
        return D.PolicyDecider(str(Path(runs) / f"policy_{setting[0]}" / "policy.pt"), encoder,
                               mode="mean" if setting.endswith("mean") else "sample")
    return {"E": lambda: D.OracleDecider(tau), "F": lambda: D.GreedyOracleDecider(tau),
            "G": D.ProbeDeepenDecider, "H": D.FixedDeepDecider, "I": D.BayesDecider}[setting]()


class StainOverlay:
    """Draws the stain field as thin, semi-transparent squares on the table top of an mjvScene."""

    def __init__(self, env: WipeEnv, block: int = 3):
        f = env.field
        self.block, self.n = block, f.n // block
        size = f.res * block
        c = (np.arange(self.n) + 0.5) * size
        self.x, self.y = np.meshgrid(f.origin[0] + c, f.origin[1] + c, indexing="ij")
        self.half = np.array([size / 2, size / 2, 0.0004])
        self.z = env.scene.table_height + 0.0005
        self.rgb = STAIN_RGB / 255.0
        self.mat = np.eye(3).flatten()

    def blocks(self, amount: np.ndarray) -> np.ndarray:
        b = self.block
        return amount[:self.n * b, :self.n * b].reshape(self.n, b, self.n, b).mean(axis=(1, 3))

    def add(self, scn, amount: np.ndarray, blocked: bool = False) -> None:
        a = amount if blocked else self.blocks(amount)
        for i, j in zip(*np.nonzero(a > 0.03)):
            if scn.ngeom >= scn.maxgeom:
                return
            rgba = np.append(self.rgb, min(1.0, STAIN_ALPHA * a[i, j]))
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, self.half,
                                np.array([self.x[i, j], self.y[i, j], self.z]), self.mat, rgba)
            scn.ngeom += 1


class VideoRecorder:
    """Wraps a WipeEnv (API used by run_episode) and renders frames of everything it does."""

    W, H, PANEL = 640, 480, 420

    def __init__(self, env: WipeEnv, setting: str, tau: float, fps: int, speed: float):
        self.env, self.setting, self.tau = env, setting, tau
        self.fps, self.speed = fps, speed
        self.overlay = StainOverlay(env)
        self.renderer = mujoco.Renderer(env.model, height=self.H, width=self.W, max_geom=10000)
        self.data = mujoco.MjData(env.model)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [env.scene.workspace_center_xy[0] - 0.08, 0.0, env.scene.table_height + 0.30]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.6, 145.0, -24.0
        self.font = ImageFont.load_default(size=17)
        self.small = ImageFont.load_default(size=14)
        self.frames, self.log = [], []
        self.stain_k, self.wipe_k, self.image = 0, 0, None
        self.last = "-"

    # --- WipeEnv API ---
    def reset(self, tau, stain_seed=None, amount=None):
        self.image = self.env.reset(tau, stain_seed, amount)
        self.stain_k, self.wipe_k = 1, 0
        self._still(f"Stain 1 of 3", 1.0)
        return self.image

    def new_stain(self, stain_seed=None, amount=None):
        self.image = self.env.new_stain(stain_seed, amount)
        self.stain_k, self.wipe_k = self.stain_k + 1, 0
        self._still(f"Stain {self.stain_k} of 3", 1.0)
        return self.image

    def step(self, depth):
        self.wipe_k += 1
        every = max(1, int(round(self.speed / (self.fps * self.env.dt))))
        snaps, count = [], [0]

        def hook(force):
            count[0] += 1
            if count[0] % every == 0:
                snaps.append((self.env.data.qpos.copy(),
                              self.overlay.blocks(self.env.field.preview_amount(self.tau)), force))

        self.env.on_step = hook
        image, info = self.env.step(depth)
        self.env.on_step = None
        status = f"Wipe {self.wipe_k} at depth {100 * depth:.2f} cm"
        for qpos, stain, force in snaps:
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.env.model, self.data)
            self.frames.append(self._frame(self.data, stain, status, f"contact force {force:5.1f} N", blocked=True))
        self.last = (f"removed {100 * info['removed_fraction']:.0f} % of the stain, "
                     f"mean force {info['mean_force']:.1f} N")
        self.log.append((self.stain_k, self.wipe_k, depth, info["removed_fraction"], info["mean_force"]))
        self.image = image
        self._still(f"Wipe {self.wipe_k}: {self.last}", 1.2)
        return image, info

    def __getattr__(self, name):
        return getattr(self.env, name)

    # --- drawing ---
    def _still(self, status: str, seconds: float) -> None:
        frame = self._frame(self.env.data, self.env.field.amount, status, "")
        self.frames += [frame] * int(seconds * self.fps)

    def _frame(self, data, amount, status: str, live: str, blocked: bool = False) -> np.ndarray:
        self.renderer.update_scene(data, camera=self.cam)
        self.overlay.add(self.renderer.scene, amount, blocked)
        view = self.renderer.render()
        canvas = Image.new("RGB", (self.W + self.PANEL, self.H + 60), (245, 245, 245))
        canvas.paste(Image.fromarray(view), (0, 0))
        side = 300
        canvas.paste(Image.fromarray(self.image).resize((side, side), Image.NEAREST), (self.W + 60, 30))
        dr = ImageDraw.Draw(canvas)
        dr.text((self.W + 60, 8), "overhead camera (what the models see)", fill=(60, 60, 60), font=self.small)
        lines = [f"{self.setting}: {DESCRIPTIONS.get(self.setting, '')}",
                 f"hidden tau = {self.tau:.1f} N (oracle depth {100 * oracle_depth(self.tau):.2f} cm)",
                 f"stain {self.stain_k} of 3; objective: F_max {F_MAX:g} N, lambda {LAMBDA_FORCE:g}"]
        for k, line in enumerate(lines):
            dr.text((self.W + 20, 345 + 22 * k), line, fill=(20, 20, 20), font=self.small)
        dr.text((12, self.H + 8), status, fill=(20, 20, 20), font=self.font)
        dr.text((12, self.H + 32), live or f"last wipe: {self.last}", fill=(90, 40, 20), font=self.font)
        return np.asarray(canvas)


class ViewerRunner:
    """Wraps a WipeEnv for the interactive viewer: live robot, stain updated after each wipe."""

    def __init__(self, env: WipeEnv, speed: float):
        import mujoco.viewer
        self.env, self.speed = env, speed
        self.overlay = StainOverlay(env)
        self.viewer = mujoco.viewer.launch_passive(env.model, env.data)
        self.t0, self.steps = None, 0

    def _show_stain(self, amount=None):
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0
            self.overlay.add(self.viewer.user_scn, self.env.field.amount if amount is None else amount)
        self.viewer.sync()

    def reset(self, tau, stain_seed=None, amount=None):
        image = self.env.reset(tau, stain_seed, amount)
        self._show_stain()
        return image

    def new_stain(self, stain_seed=None, amount=None):
        image = self.env.new_stain(stain_seed, amount)
        print("  new stain")
        self._show_stain()
        time.sleep(1.0)
        return image

    def step(self, depth):
        self.t0, self.steps = time.perf_counter(), 0

        def hook(force):
            self.steps += 1
            if self.steps % 10 == 0:
                if not self.viewer.is_running():
                    raise KeyboardInterrupt
                if self.steps % 100 == 0:          # stain as it is being wiped, every 0.2 s of simulation
                    self._show_stain(self.env.field.preview_amount(self.env.tau))
                self.viewer.sync()
                lag = self.steps * self.env.dt / self.speed - (time.perf_counter() - self.t0)
                if lag > 0:
                    time.sleep(lag)

        self.env.on_step = hook
        image, info = self.env.step(depth)
        self.env.on_step = None
        print(f"  wipe at {100 * depth:.2f} cm: removed {100 * info['removed_fraction']:.0f} %, "
              f"mean force {info['mean_force']:.1f} N")
        self._show_stain()
        time.sleep(1.0)
        return image, info

    def __getattr__(self, name):
        return getattr(self.env, name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=int, default=0, help="index of the test table (same order as evaluate.py)")
    ap.add_argument("--tau", type=float, default=None, help="override the table's tau (N)")
    ap.add_argument("--settings", nargs="+", default=["D"])
    ap.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer instead of a video")
    ap.add_argument("--speed", type=float, default=8.0, help="playback speed relative to real time")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--encoder", default="runs/encoder/encoder.pt")
    ap.add_argument("--out", default="runs/videos")
    ap.add_argument("--list-tables", type=int, default=0, help="print tau of the first N test tables and exit")
    ap.add_argument("--f-max", type=float, default=None)
    ap.add_argument("--lambda-force", type=float, default=None)
    args = ap.parse_args()

    if args.list_tables:
        for k, (tau, _) in enumerate(test_tables(args.list_tables)):
            print(f"table {k:>3}: tau = {tau:5.2f} N, oracle depth {100 * oracle_depth(tau):.2f} cm")
        return
    tau, seeds = test_tables(args.table + 1)[args.table]
    tau = args.tau if args.tau is not None else tau
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = WipeEnv()
    for setting in args.settings:
        print(f"Table {args.table} (tau = {tau:.2f} N), setting {setting}: {DESCRIPTIONS.get(setting, '')}")
        decide = make_decider(setting, tau, args.runs, args.encoder)
        torch.manual_seed(int(round(tau * 1e6)) % 2**31)            # as in evaluate.py
        shown = ViewerRunner(env, args.speed) if args.viewer else VideoRecorder(env, setting, tau, args.fps, args.speed)
        noisy = NoisyCameraEnv(shown, np.random.default_rng([TEST_SEED, int(round(tau * 1e6)), *seeds, 0]))
        try:
            ep = run_episode(noisy, tau, seeds, decide)
        except KeyboardInterrupt:
            print("  viewer closed")
            return
        total_force = sum(r["mean_force"] for r in ep["records"])
        print(f"  {len(ep['records'])} wipes, cleaned {', '.join(f'{c:.2f}' for c in ep['cleaned'])}, "
              f"score {episode_score(ep['cleaned'], total_force):+.3f}")
        if args.viewer:
            input("  press Enter to continue")
            shown.viewer.close()
            continue
        import imageio.v2 as imageio
        path = out / f"table{args.table}_{setting}.mp4"
        with imageio.get_writer(path, fps=args.fps, codec="libx264", quality=7, macro_block_size=1) as w:
            for frame in shown.frames:
                w.append_data(frame)
        print(f"  saved {path} ({len(shown.frames) / args.fps:.0f} s)")


if __name__ == "__main__":
    main()
