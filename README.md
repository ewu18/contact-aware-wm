# Learning Contact-Aware Visual World Models from Action Outcomes

CS 2883R final project (Fall 2026) — Yanchuan Tang, Mingjun Wu.

**Final report:** [CS2883R_Final_Report.pdf](docs/report/CS2883R_Final_Report.pdf) (ACM format;
LaTeX source in [`docs/report/source`](docs/report/source)).

<p align="center">
  <img src="docs/media/demo_D_table129.gif" width="720"
       alt="Closed-loop episode of world model D with spatial memory on an unseen test table: the Franka Panda wipes three spills; beside the simulation are the overhead camera image, the 18 chosen press depths and the hidden map of the force needed (5, 10 and 15 N)">
</p>
<p align="center"><sub>
  World model D with spatial memory on an unseen test table (MuJoCo, 6x speed; <a href="docs/media/demo_D_table129.mp4">MP4</a>).
  Spill 1: the first wipe uses about the same depth everywhere, the second presses deeper only on the
  two patches that stayed dirty. Spills 2 and 3: one wipe each, with depths that follow the hidden map
  (bottom right, never shown to the model). Wipes per spill: 2, 1, 1.
</sub></p>

A Franka Panda wipes stains off a table under Cartesian impedance control. The commanded depth `d` of
the tool target below the table sets the contact force. The force needed to remove the stain, the
cleaning threshold `tau`, cannot be seen in the image: it only shows up in the outcome of a wipe. The
research question is whether action-outcome history lets the robot pick the right depth, and whether
a world model with planning beats a direct policy given the same history.

The repository contains the MuJoCo environment, two versions of the task, the models of a 2 x 2
comparison (Diffusion Policy / world model + planner, each without / with history) and their
closed-loop evaluation:

- **One-dimensional task** (pilot): one hidden `tau` per table, one depth per wipe. Exact references
  (oracle, Bayes), but the image enters the decision only as one number, the fraction removed.
- **Spatial task** (main): `tau` varies over the table (2-3 hidden regions) and an action is 18 depths,
  one per patch of a fixed 6 x 3 grid (0 = skip). Where the stain is, where it resisted and what the
  next frame will look like all matter for the decision.

Design decisions, every evaluation round and the analysis are recorded in
[`docs/experiment_design.md`](docs/experiment_design.md).

## Overview

<table>
  <tr>
    <td align="center" valign="top" width="42%">
      <img src="docs/figures/fig_a_contact.png" height="340"
           alt="Panel a: the controller places its target a depth d below the table surface; the depth needed depends on hidden properties">
    </td>
    <td align="center" valign="top" width="58%">
      <img src="docs/figures/fig_b_same_image.png" height="340"
           alt="Panel b: two tables look identical; the same shallow wipe cleans the low-threshold table and does almost nothing on the high-threshold one">
    </td>
  </tr>
  <tr>
    <td valign="top"><sub><b>(a) Contact through impedance.</b> The controller places its target a depth
      <code>d</code> below the surface; the deeper the target, the harder the pad presses. The depth that
      cleans depends on hidden properties of the table. In the experiments only the threshold
      <code>tau</code> varies; the pad stiffness is fixed.</sub></td>
    <td valign="top"><sub><b>(b) Same image, different outcome.</b> Two tables look identical, but A has a
      low <code>tau</code> and B a high one: the same shallow wipe cleans A and does almost nothing on B.
      Only the outcome of a wipe tells them apart. In the spatial task, A and B are regions of one
      table.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/figures/fig_c_model.png" width="560"
       alt="Panel c: the image goes through an encoder to a latent z; the world model F takes z, the action (18 depths) and the history h and predicts the next latent; a stain head reads off the predicted cleaning; the planner picks the action that maximises J, executes it, observes the next image and updates h">
</p>
<p align="center"><sub>
  <b>(c) World model with history.</b> An encoder maps the image to a latent map <code>z</code>. The
  world model <code>F</code> takes <code>z</code>, a candidate action (18 depths) and the history
  <code>h</code>, a spatial memory of past wipes (image before, action, image after), and predicts the
  next latent; a stain head reads off the predicted cleaning <code>c</code>. The planner scores
  candidate actions with <code>J = cleaning - 0.05 x force</code>, executes the best one, and the new
  image updates <code>h</code>. The baseline is a Diffusion Policy with the same encoder and memory that
  outputs the 18 depths directly.
</sub></p>

## Results

Episode score = stain removed over three spills - 0.05 x total force (max 3). Spatial task, 200 unseen
test tables, noisy camera; the safety limit is lowered at test time without retraining.

| setting | F_max 22 N | 16 N | 14 N |
|---|---|---|---|
| A  Diffusion Policy | +1.79 | +1.67 | +1.25 |
| B  Diffusion Policy + spatial memory | +2.00 | +1.86 | +1.38 |
| C  world model + planner | +1.92 | +1.80 | +1.40 |
| D  world model + spatial memory + planner | +2.02 | +1.90 | +1.59 |
| Ds world model + scalar memory (ablation) | +1.91 | +1.81 | +1.49 |
| oracle (knows the tau map) | +2.11 | +1.96 | +1.63 |
| deepest safe depth on the stained patches (no inference) | +1.40 | +1.44 | +0.76 |
| deepest safe depth on every patch (no vision) | -0.17 | -0.30 | -1.76 |

1. Memory helps both families (B - A +0.21, D - C +0.11 at 22 N), from the second spill on.
2. The memory has to be spatial: with only one removed fraction per past wipe (Ds) the score is that
   of no memory (Ds - C -0.006 +- 0.007); the image memory adds +0.11.
3. Under the training objective the policy with memory matches the world model (D - B +0.018); when
   the objective changes at test time the world model pulls ahead (+0.037 at 16 N, +0.207 at 14 N),
   because the planner stops wiping regions it can no longer clean and the imitation policy does not.
4. Open issue: the world models recognize training tables from the stain (next-frame error on the
   first wipe 0.08 on training tables, 0.18 on new ones).

**Pixel-space dynamics control (fresh paired rerun, one training seed).** P predicts the next RGB
frame; D predicts the next spatial latent map. Both use the same action-outcome memory, frozen
stain-mask reader and planner, with about 1.7 million parameters each. On the same 200 unseen
tables, the score was:

| setting | 22 N | 16 N | 14 N |
|---|---:|---:|---:|
| D, fresh latent rerun | +2.020 | +1.881 | +1.579 |
| P, RGB dynamics | +2.025 | +1.904 | +1.589 |
| paired P - D, mean +- standard error | +0.005 +- 0.004 | +0.022 +- 0.003 | +0.010 +- 0.002 |

P was comparable at 22 N and slightly better under tighter limits. Offline next-frame stain error
was 0.044 for P and 0.047 for D on unseen validation tables. On this RTX A6000, training took
14.9 minutes for P versus 6.8 for D; 200 closed-loop episodes took about 1.3 versus 0.5 minutes.
Thus the evidence here supports latent dynamics as a cheaper representation, not as a higher-scoring
one. This controls the dynamics prediction space: both models still encode history and read stains
through the same frozen latent encoder. See [the full comparison](docs/experiment_design.md).

One-dimensional task (100 test tables, 22 N): A -0.51, B +0.44, C -0.56, D +0.27 (+0.43 with the
decoded prediction), oracle +0.88; memory is worth +0.83 to +0.95 there, where the current image
carries no information about `tau`. With the limit lowered to 16 N / 14 N the world model's lead over
the policy goes from -0.05 to +0.22 / +0.76.

## Reproducing the spatial task

After the setup below (about 1.5 h on a 16-core laptop with an RTX 5060; the scripts print their checks):

```bash
uv run python scripts/check_patch_env.py              # builds the physics cache (4 min), checks it against MuJoCo
uv run python scripts/patch_references.py             # reference deciders, no learning
uv run python scripts/generate_patch_dataset.py       # 4000 episodes into data/patch_v1 (3 min)
uv run python scripts/train_patch_encoder.py          # shared spatial encoder (8 min)
uv run python scripts/train_patch_world_model.py --models C D Ds     # world models (45 min)
uv run python scripts/train_patch_policy.py           # Diffusion Policies A, B (32 min)
uv run python scripts/evaluate_patch.py               # closed loop, F_max 22 N
uv run python scripts/evaluate_patch.py --f-max 16 --out runs/patch_eval_fmax16
uv run python scripts/evaluate_patch.py --f-max 14 --out runs/patch_eval_fmax14
```

To compare prediction in RGB pixel space against the spatial latent dynamics model D, train P on
the same generated dataset and run both on the same test tables:

```bash
uv run python scripts/train_patch_pixel_world_model.py
uv run python scripts/evaluate_patch.py --settings D P --tables 200 --out runs/patch_eval_pixel_latent
uv run python scripts/evaluate_patch.py --settings D P --tables 200 --f-max 16 --out runs/patch_eval_pixel_latent_fmax16
uv run python scripts/evaluate_patch.py --settings D P --tables 200 --f-max 14 --out runs/patch_eval_pixel_latent_fmax14
```

P predicts the next 128 x 128 RGB frame. D predicts the next 16 x 32 x 32 latent map. Both use
spatial action-outcome memory, the frozen stain-mask reader, and the same planner. The history
encoder is latent in both, so this specifically tests the dynamics prediction space.

The 200 paired test-table results for the pixel comparison are committed under `results/` as
`pixel_vs_latent_fmax22.json`, `pixel_vs_latent_fmax16.json`, and
`pixel_vs_latent_fmax14.json`; P's validation metrics are in `pixel_offline_metrics.json`.
Datasets, trained models, other evaluation outputs and the physics caches (`data/`, `runs/`,
`cache/`) are not in the repository.

A video of one closed-loop episode (one test table, three spills) with a trained model, rendered from
the MuJoCo simulation with the arm moving continuously between strokes:

```
uv run --with imageio-ffmpeg python scripts/render_demo.py                 # world model D, table picked automatically
uv run --with imageio-ffmpeg python scripts/render_demo.py --setting B --table 12 --f-max 14
uv run --with imageio-ffmpeg python scripts/render_demo.py --setting P --table 12  # pixel world model
```

It writes `runs/demo/demo_<setting>_table<K>.mp4`; `--with imageio-ffmpeg` supplies ffmpeg for this
run only (not needed if ffmpeg is on the PATH).

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/) and locked in `uv.lock`: Python 3.12,
MuJoCo 4.0.1, PyTorch 2.11.0 (CUDA 12.8 build, needs NVIDIA driver >= 570) and every transitive
dependency at an exact version. Windows and Linux are supported. Run everything from the repository root.

```bash
uv sync                                       # creates .venv with exactly the locked versions
uv run python scripts/fetch_menagerie.py      # Franka Panda model at the pinned Menagerie commit
uv run python scripts/check_install.py mujoco_menagerie/franka_emika_panda/scene.xml
```

Run scripts with `uv run python scripts/...`, or activate `.venv` first
(`.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on Linux) and use `python` as before.
After a `git pull` that changes `uv.lock`, run `uv sync` again. To change a dependency, edit
`pyproject.toml`, run `uv lock`, and commit both files.

On a headless Linux server, set `MUJOCO_GL=egl` for offscreen rendering.

Same versions do not mean bit-identical numbers across machines: different GPUs and CPUs round floating
point differently, so evaluation scores agree within their standard errors, not to the last digit.

## Quick start

```python
import numpy as np
from env.wipe_env import WipeEnv
from env.patch_env import PatchWipeEnv

env = WipeEnv()                             # one-dimensional task
image = env.reset(tau=10.0, stain_seed=0)   # 128 x 128 RGB overhead image of the stained table
image, info = env.step(depth=0.015)         # one full zig-zag wipe at d = 1.5 cm
print(info["removed_fraction"], info["mean_force"])

env = PatchWipeEnv()                        # spatial task (MuJoCo; CachedPatchWipeEnv uses the cache)
image = env.reset(tau_seed=0, stain_seed=0) # hidden tau map and a spill
action = np.zeros((6, 3))                   # one depth per patch, 0 = skip
action[2:4, :] = 0.015
image, info = env.step(action)
print(info["removed_fraction"], info["mean_force"], info["n_strokes"])
```

## Code layout

| File | Contents |
|---|---|
| `env/scene.py` | Scene built with `MjSpec`: Panda (no gripper) on a pedestal, table, wiping tool with a compressible sponge pad, fixed overhead camera, `home` and `park` keyframes |
| `env/controller.py` | Cartesian impedance controller `tau = J^T (K e - D v) + bias + null-space`, joint-space PD for large moves, min-jerk interpolation |
| `env/contact.py` | Pad–table normal force from MuJoCo contacts (privileged, environment only) |
| `env/stain.py` | Stain grid (2 mm cells), random stain generator, removal rule `r = sigmoid((F_bar - tau) / w)` |
| `env/render.py` | Overhead pinhole camera, table-to-image homography, stain overlay, robot-pixel counter |
| `env/wipe_env.py` | `WipeEnv`: one action = one zig-zag wipe of the workspace at depth `d` |
| `env/task.py` | Task constants: `TAU_RANGE`, `F_MAX`, `LAMBDA_FORCE`, `DEPTH_RANGE`, and the oracle depth `oracle_depth(tau)` |
| `env/camera_noise.py` | Camera noise model (pixel noise and exposure jitter) applied when images are observed, and a `WipeEnv` wrapper for evaluation |
| `env/patch_env.py` | Spatial task `PatchWipeEnv`: hidden tau map (2-3 regions), action = one depth per patch (6 x 3), one independent stroke per patch, larger stains |
| `env/patch_task.py` | Spatial task: episodes, score, and reference deciders (oracles that know the tau map, probe-and-deepen, fixed depth) |
| `env/patch_dataset.py` | Spatial task: data-collection schedules, oracle labels for every wipe, episode file format |
| `env/patch_cache.py` | Physics cache for the spatial task: one MuJoCo stroke per (patch, depth); `CachedPatchWipeEnv` |
| `env/dataset.py` | Episode file format (`save_episode` / `load_episode`) and the data-collection depth schedules |
| `env/physics_cache.py` | Precomputed wipe physics: one MuJoCo wipe per depth (0–3 cm every 0.1 mm), linear interpolation in between; `CachedWipeEnv` has the same interface as `WipeEnv` (see *Fast physics* below) |
| `scripts/generate_dataset.py` | Parallel dataset generation (one worker per core), resumable, with a summary and `manifest.json` |
| `scripts/check_*.py` | One check per build step; together they form the regression test suite |
| `learning/data.py`, `learning/models.py` | Frame cache with pixel-aligned stain masks; shared image encoder and stain-mask decoder |
| `learning/patch_data.py`, `learning/patch_models.py` | Spatial task: frame cache with pixel-aligned masks, tau maps and patch layout; spatial encoder (image -> 16 x 32 x 32 latent map) and mask decoder |
| `scripts/train_patch_encoder.py` | Spatial task: trains the encoder + decoder and checks what it reads per patch (stain amount, removed fraction) |
| `learning/patch_world_model.py` | Spatial task: action planes, spatial memory of past wipes, world model predicting the next latent map, per-patch planner reading the predicted next frame |
| `learning/patch_pixel_world_model.py`, `scripts/train_patch_pixel_world_model.py` | Matched RGB-to-RGB dynamics model P, trained on the same wipes as latent model D; uses the same history, frozen mask reader and planner |
| `scripts/train_patch_world_model.py` | Spatial task: trains world models C (no history) and D (spatial memory); offline checks of next-frame prediction and of the planner against the oracle |
| `learning/patch_policy.py`, `scripts/train_patch_policy.py` | Spatial task: Diffusion Policies A (no history) and B (spatial memory) over the 18 depths, imitating the oracle; offline check of their actions against the oracle |
| `learning/patch_deciders.py`, `scripts/evaluate_patch.py` | Spatial task: world-model decider (images and own past actions only) and closed-loop evaluation on the test tables, with the references alongside |
| `scripts/render_demo.py` | Spatial task: video of one closed-loop episode of a trained model (or the oracle) from the MuJoCo simulation: side view, overhead camera, chosen depths, hidden tau map |
| `scripts/train_encoder.py` | Trains the encoder + mask decoder and checks that the latent reads the action outcome |
| `learning/policy.py` | Diffusion Policy (DDPM over the depth) with the same encoder and history features as world model D |
| `learning/world_model.py` | History encoder, latent world model with an outcome head, and the depth planner |
| `scripts/train_world_model.py` | Trains world models C (no history) and D (with history); offline checks of outcome prediction and planned depths |
| `learning/deciders.py` | Deciders for closed-loop evaluation: world model + planner (C, D) and the reference points (oracle, Bayes-optimal, probe-and-deepen, fixed deep) |
| `scripts/evaluate.py` | Closed-loop evaluation in MuJoCo on held-out tables, plus the two key experiments |
| `scripts/check_calibration.py` | Offline check of the world models against the Bayes-optimal reference: prediction bias near the decision, planned depth, and regret, by history type |
| `scripts/train_policy.py` | Trains Diffusion Policies A (no history) and B (with history) on oracle-relabeled depths |
| `scripts/collect_on_policy.py` | Collects episodes with world model D choosing the depths (plus exploration), for data aggregation |
| `scripts/closed_loop_regret.py` | Replays the evaluation episodes and judges each closed-loop decision against the Bayes choice for the same history |
| `scripts/compare_objectives.py` | Difference in differences between two evaluations of the same tables under different objectives |
| `scripts/watch_episode.py` | Renders an evaluation episode as a video (robot wiping the stain, overhead image, numbers) or shows it in the MuJoCo viewer |
| `scripts/analyze_eval.py` | Breaks the evaluation results down: score into cleaning and force cost, per stain, and by tau |
| `scripts/generate_fast_dataset.py` | Development only: same episode format from the measured response curve, without physics (seconds instead of hours) |
| `experiments/toy_check.py` | Scalar (non-image) version of the 2 x 2 comparison, to validate the design |
| `docs/experiment_design.md` | Central claim, the 2 x 2 comparison, reference points, metrics, key experiment, toy results |

## Checks

Each script prints its checks and saves figures under `outputs/`.

| Script | What it verifies |
|---|---|
| `scripts/check_install.py mujoco_menagerie/franka_emika_panda/scene.xml` | MuJoCo loads the Panda, steps, and renders offscreen |
| `scripts/check_scene.py` | TCP pose in `home` / `park`, camera coverage of the workspace |
| `scripts/check_controller.py` | Free-space tracking: hold, descend, 10 cm square (errors of a few mm, no contacts) |
| `scripts/check_contact.py` | Depth to force: static force `= K_eff * d` within 1 %, no bounce; sliding force averages |
| `scripts/check_stain.py` | Stain generator, removal rule, one physical stroke (band width, removal vs. depth, tau shift) |
| `scripts/check_render.py` | Homography accuracy (< 0.25 px), arm out of view, stain round trip through the image |
| `scripts/check_wipe.py` | Full wipes: coverage, removal, episode logging; `--compare-park` checks the photo shortcut |
| `scripts/check_env.py` | Environment acceptance: removal vs. depth for tau = 4–18 N, linear tau shift, cost terms |
| `scripts/check_physics_cache.py` | Physics cache vs. MuJoCo on the same seeds: bit-identical on grid depths, interpolation error between them, episode scores |
| `scripts/check_patch_env.py` | Spatial task: coverage of the patches, spills vs. tau regions, patch cache vs. MuJoCo, demo figure |
| `scripts/patch_references.py` | Spatial task: scores of the reference deciders, and what location, outcome, memory and tau are each worth |
| `scripts/generate_patch_dataset.py` | Spatial task: parallel, resumable dataset generation with a summary |

## Generating data (one-dimensional task)

```powershell
python scripts/generate_dataset.py --episodes 2000 --out data/v1
```

Each episode is one table (`tau ~ Uniform(4, 16) N`) with three random stains in a row; each stain is
wiped until less than 10 % is left or 3 wipes were used. Depths come from one of three schedules:
increasing (50 %: start shallow, deepen 0.2–0.8 cm per wipe), random (30 %: uniform over 0–3 cm),
near-oracle (20 %: the oracle's 95 % depth plus noise). The default number of workers is the CPU count
minus two. Episodes are written one `.npz` file each (format in `env/dataset.py`); rerunning the same
command resumes an interrupted run.

## Fast physics (cache)

Without physical parking, a wipe's physics depends on the depth only: every wipe starts from the same
reset arm state and follows the same path, the stain is a grid that only records force and contact
time under the pad, and `tau` enters only the removal sigmoid after the wipe. `env/physics_cache.py`
therefore runs MuJoCo once per depth on a 0.1 mm grid (301 wipes, a few minutes on all cores, about
110 MB under `cache/`) and stores each cell's force-time and contact time, the 0.5 s peak force and the
other-contact count. A cached wipe interpolates between the two neighbouring depths and then applies
the same removal rule and rendering; it takes about a millisecond instead of several seconds. Depths
on the planners' 0.05 cm grid are grid nodes, where the cache is bit-identical to MuJoCo.

```bash
uv run python scripts/check_physics_cache.py                 # builds the cache, then compares with MuJoCo
uv run python scripts/evaluate.py ...                         # cached by default; --physics mujoco to simulate
```

The cache directory is named by a hash of the compiled model, the wipe configuration, the stain grid,
the MuJoCo version and the source of the physics modules, so any change to the physics triggers a
rebuild. Physical parking (`WipeConfig(physical_park=True)`) and the videos of `scripts/watch_episode.py`
always simulate. `generate_dataset.py`, `collect_on_policy.py` and `evaluate.py` use the cache by
default (`--physics mujoco` simulates every wipe). Results reported before the cache existed were
produced with MuJoCo; rerunning the 22 N evaluation with the cache reproduced them (see
`docs/experiment_design.md`, *Physics cache*).

## Main design choices

- **Only `tau` varies.** The wiping path is fixed; the only action is the depth `d`.
- **Depth sets force.** Steady contact force is `F = K_eff * d` with `1 / K_eff = 1 / K_z + 1 / k_sponge`
  (`K_z = 1000 N/m`, `k_sponge = 3000 N/m`, so `K_eff = 750 N/m`; 3 cm gives 22.5 N).
- **Compressible sponge pad.** A rigid pad hops while sliding: the arm's inertia couples the backward
  friction force into an upward acceleration of the pad. A spring-damper "sponge" between the tool and
  the pad keeps it on the table.
- **Pass-averaged force.** The instantaneous force still oscillates while sliding, so each cell's
  removal uses the force averaged over the time the pad was over it.
- **Fixed overhead camera.** 0.9 m above the workspace center, looking straight down; 128 x 128 images
  (about 3.1 mm per pixel). Before/after images are pixel-aligned.
- **Photos with the arm out of view.** By default the renderer hides the robot instead of simulating the
  move to `park`; `WipeConfig(physical_park=True)` does the real move, and both give the same images.
- **Cost of pressing hard.** Per-wipe planning objective `J = removal - 0.05 * mean_force`; wipes whose
  0.5 s peak force exceeds `F_MAX = 22 N` are unsafe; tables use `tau` in [4, 16] N (all cleanable safely).
- **Episodes with three stains on the same table**, so that what is learned about the table on one stain
  pays off on the next. Episode metric: stains cleaned minus `0.05 * total force`.

## Status

- [x] Simulation environment and acceptance checks; physics caches for both tasks
- [x] One-dimensional task: encoder, 2 x 2 (A, B, C, D), references (oracle, greedy Bayes, probing),
      closed-loop evaluation, test-time objective change, key experiment (same image, different `tau`)
- [x] Spatial task: environment, references, data, encoder, world models C / D / Ds, Diffusion
      Policies A / B, closed-loop evaluation at three safety limits
- [x] Pixel-space world model against the latent one (same score, higher cost; see *Results*)
- [x] Final report ([PDF](docs/report/CS2883R_Final_Report.pdf))
- [ ] More training tables (the world models memorize training tables)
- [ ] A variant with visible table materials and hidden thresholds is prototyped on the branch
      `table-materials` (not merged)

## License

The code in this repository is released under the [MIT License](LICENSE). The Franka Panda model is
not part of the repository: `scripts/fetch_menagerie.py` downloads it from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), where it keeps its own license.
