# Learning Contact-Aware Visual World Models from Action Outcomes

CS 2883R final project (Fall 2026) — Yanchuan Tang, Mingjun Wu.

A Franka Panda wipes stains off a table under Cartesian impedance control. The commanded depth `d` of
the tool target below the table sets the contact force. Each table has a hidden cleaning threshold
`tau` (the force needed to remove the stain) that cannot be seen in the image: it only shows up in
the outcome of a wipe. The research question is whether action-outcome history lets the robot pick
the right depth, and whether a world model with planning beats a direct policy given the same history.

This repository currently contains the simulation environment (MuJoCo). Models and experiments come
next.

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
from env.wipe_env import WipeEnv

env = WipeEnv()
image = env.reset(tau=10.0, stain_seed=0)   # 128 x 128 RGB overhead image of the stained table
image, info = env.step(depth=0.015)         # one full zig-zag wipe at d = 1.5 cm
print(info["removed_fraction"], info["mean_force"])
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
| `scripts/train_patch_world_model.py` | Spatial task: trains world models C (no history) and D (spatial memory); offline checks of next-frame prediction and of the planner against the oracle |
| `learning/patch_policy.py`, `scripts/train_patch_policy.py` | Spatial task: Diffusion Policies A (no history) and B (spatial memory) over the 18 depths, imitating the oracle; offline check of their actions against the oracle |
| `learning/patch_deciders.py`, `scripts/evaluate_patch.py` | Spatial task: world-model decider (images and own past actions only) and closed-loop evaluation on the test tables, with the references alongside |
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

## Generating data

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

- [x] Steps 1–8: simulation environment and acceptance checks
- [x] Data collection schedules and parallel dataset generation
- [x] Small dataset (200 episodes) and a toy (non-image) check of the 2 x 2 design
- [x] Image encoder: on 2000 episodes, outcome read from the latent with error 0.009 (correlation 0.999)
- [x] World models C and D + planner, offline (2000 episodes): outcome error with history 0.046 (D) vs.
      0.151 (C); planned depth on a new stain correlates with tau at 0.88 (D) vs. -0.03 (C)
- [ ] Closed-loop evaluation of C, D and the reference points (code done)
- [ ] Diffusion Policy baselines (with and without history)
- [ ] 2 x 2 comparison, reference baselines, key experiment (same image, different `tau`)
