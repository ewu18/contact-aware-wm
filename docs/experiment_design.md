# Experiment design

## Central claim

1. **Main claim (memory).** Action-outcome history lets a robot infer a contact property it cannot
   see — the cleaning threshold `tau` — and choose the right pressing depth.
2. **Secondary claim (world model).** Given the same history, a world model with planning does better
   (or worse) than a direct policy. We do not presuppose the direction: the main claim does not depend
   on it, and a tie or a win for the policy is a reportable finding.

## Task structure

One episode = one table (one hidden `tau ~ Uniform(4, 16) N`) with `N_STAINS = 3` stains that appear one
after another. Each stain gets at most `MAX_WIPES_PER_STAIN = 3` wipes and is done once less than
`CLEAN_THRESHOLD = 10 %` of it is left. The action-outcome history carries over from stain to stain.

Why several stains: with a single stain, the best strategy under uncertainty is one fairly deep first
wipe, which cleans most tables at once; there is then no later decision that could use what the first
wipe revealed, and memory has almost no value (toy check: score 0.00 without history vs. -0.01 with it
for the world model). With repeated stains on the same table, what the robot learns about the table on
earlier stains pays off on later ones — the situation of a robot that cleans the same surface again
and again.

The proposal's main method (a history-conditioned world model) changes two things at once compared
with its baseline (a reactive policy without history): it adds memory *and* a world model. Following
the professor's feedback, we separate the two with a 2 x 2 design.

## The 2 x 2 comparison

All four models share the same dataset, image encoder, and history encoder. The history `h_t`
summarizes previous actions and outcomes: `(d_k, I_before_k, I_after_k)` for `k < t`.

|                         | no history | with history `h_t` |
|-------------------------|------------|--------------------|
| direct policy (Diffusion Policy) | **A** | **B** |
| world model + planner   | **C**      | **D** (proposal's main method) |

- **Memory effect** (main claim): B vs. A and D vs. C.
- **World-model effect** (secondary claim): C vs. A and D vs. B.

### How each model decides

- **Direct policy (A, B):** image (+ history) -> depth. Trained by behavior cloning on
  **oracle-relabeled** actions: the images and histories in the dataset are kept, and the target
  action at every step is replaced by the oracle's choice `oracle_depth(tau)` (env/task.py). Imitating
  the logged actions would be unfair: most of them are random or follow a fixed increasing schedule.
  Note for the report: the policies receive oracle supervision that the world models do not.
- **World model + planner (C, D):** the world model predicts the outcome (remaining stain mask) of a
  candidate depth from the current image (+ history). It is trained on the raw logged transitions; any
  depths are fine, broader coverage is better. The planner scores candidate depths on a grid with
  `J = removal - LAMBDA_FORCE * mean_force` (env/task.py, `LAMBDA_FORCE = 0.05` per N; `removal` is
  the fraction of the *current* stain removed), excludes predicted-unsafe depths, and picks the best.
- **Per-wipe decision objective vs. episode metric:** the planner decides each wipe with `J` above. The
  episode is evaluated with `episode_score = sum over stains of the cleaned fraction - LAMBDA_FORCE *
  total force`. Summing the per-wipe `J` would double count, since its removal term is relative to the
  stain left before each wipe (two partial wipes would score more than one complete wipe).
- **Shared stopping rule (all settings):** once less than `CLEAN_THRESHOLD = 10 %` of the initial stain
  is left, which is visible in the image, the robot stops wiping. Without it, J would keep rewarding
  full-force wipes of an almost clean table. (An objective based on the fraction of the *initial* stain
  removed was tried in the toy and rejected: with `LAMBDA_FORCE = 0.05` it makes stopping with 20 %
  of the stain left optimal, even for the oracle.)

## Reference points (not learned)

| Setting | How it picks the depth | Role |
|---|---|---|
| E. Oracle | knows `tau`, uses `oracle_depth(tau)` | upper bound |
| F. WM + tau | world model conditioned on the true `tau` (idea from SuperMimic), with the planner | gap between inferring `tau` from history and knowing it |
| G. Probe-and-deepen rule | start shallow; if not clean, deepen by a fixed step | simple non-learned use of outcomes; learned models should beat it |
| H. Fixed deep wipe | always the deepest safe depth | cleans everything but over-presses; shows why the force cost matters |
| I. Bayes-optimal | true response model, posterior over `tau` from the history, greedy planner | the best possible decision *without* knowing `tau`: the right yardstick for B and D (the oracle line cannot be reached from a censored outcome such as "1 cm did nothing") |

## Metrics

Per episode (one table, three stains):

- `episode_score` (main metric, see above);
- mean cleaned fraction per stain, number of wipes, total force and extra force over the oracle;
- fraction of unsafe wipes (0.5 s peak force above `F_MAX = 22 N`).

Candidate extra evaluation (does not favor either side, measures it): **change the objective at test
time** (e.g. a different `LAMBDA_FORCE` or `F_MAX`). A world model with a planner re-plans without
retraining; a policy trained for the original objective cannot adapt.

## Key experiment (one convincing demonstration)

Two tables with **identical images** and different `tau` (`tau_A` low, `tau_B` high). Both are first
wiped at the same shallow depth `d1`. Each model then chooses `d2`.

Important detail: after the first wipe the images are identical only if the wipe changed nothing on
table B. A partially successful first wipe leaves a faded stain, and the current image alone then
carries some information about `tau`. The cleanest demonstration is therefore the proposal's
Fig. 1(b): `d1 = 1 cm` (about 7 N) with `tau_B >= 10 N`, which removes almost nothing, so table B
looks exactly like an untouched table.

- Models without history (A, C) then see the same input as on an untouched table and repeat their
  first-wipe choice: they cannot know that `d1` was already tried and failed.
- Models with history (B, D) know `d1` failed and should choose a deeper `d2`, close to the oracle.

Main figure: `d2` on table B as a function of `tau_B` (10–16 N), for each model, with the Bayes-optimal
and oracle lines.

Second figure (carry-over): the first depth each setting uses on the **second stain** of the same table,
as a function of `tau`. Without history it is the same for every table; with history it should follow
the Bayes-optimal line.

## Toy check results (experiments/toy_check.py)

Scalar version of the task: remaining fraction instead of images, the measured force law, same `tau`
range, depth schedules, cost, stopping rule and three-stain episodes; 2000 training episodes, 300 test
tables. The toy policy regresses the oracle depth (MSE) instead of using a diffusion model.

| setting | cleaned per stain | wipes | total force | score |
|---|---|---|---|---|
| A policy | 0.874 | 5.13 | 67.8 N | -0.77 |
| B policy + h | 0.969 | 3.43 | 46.8 N | 0.57 |
| C WM | 0.921 | 4.34 | 59.6 N | -0.22 |
| D WM + h | 0.966 | 3.56 | 48.0 N | 0.50 |
| I Bayes-optimal | 0.970 | 3.39 | 48.1 N | 0.51 |
| E oracle | 0.947 | 3.00 | 38.3 N | 0.93 |
| F WM + tau | 0.950 | 3.00 | 38.5 N | 0.92 |
| G probe-and-deepen | 0.938 | 4.44 | 53.2 N | 0.15 |
| H fixed deep | 0.999 | 3.00 | 62.7 N | -0.14 |

Findings:
- **Memory effect is large:** +1.3 (B vs. A) and +0.7 (D vs. C) in score.
- **B and D reach the Bayes-optimal level** (0.57 / 0.50 vs. 0.51): they use essentially all the
  information the history contains. The remaining gap to the oracle (0.93) is the unavoidable cost of
  learning `tau` on the first stain.
- **World model vs. policy:** without history the world model is clearly better (C -0.22 vs. A -0.77):
  under uncertainty the behavior-cloned policy outputs the *average* oracle depth and gets stuck, while
  the planner maximizes the *expected* objective. With history they are about equal (D 0.50 vs. B 0.57,
  single seed). Caveat: a real Diffusion Policy samples depths instead of averaging, so A may do better
  in the image version.
- **F matches the oracle:** cost, planner and learned removal model are consistent.
- **Key experiment 1** (d1 = 1 cm leaves table B unchanged): A and C give one depth for every `tau_B`;
  B and D deepen and follow the Bayes-optimal line (they level off near 2.3 cm, as Bayes does, because
  "no change at 1 cm" only says `tau > ~10 N`).
- **Key experiment 2** (first wipe on the second stain): A and C stay constant; B and D track the
  Bayes-optimal line and reach the oracle for high `tau` (2.30 / 2.55 cm at 14 / 16 N).

## Order of work

1. Toy (non-image) check: scalar version of world model + history and of the policy, using the
   privileged scalars in the dataset, to validate the idea and the cost before image models.
2. Image encoder and history encoder; latent world model with a stain-mask decoder; planner.
3. Diffusion Policy with and without history (oracle-relabeled).
4. 2 x 2 + reference points; key experiment.
5. Extensions: pixel-space world model (why latent rather than pixel), inverse dynamics
   regularization, broader generalization (appearance, unseen `tau`).
