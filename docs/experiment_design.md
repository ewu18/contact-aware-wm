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
  The removal comes from an **outcome head** of the world model that predicts the expected removed
  fraction directly (see "First closed-loop results" below for why reading it from the decoded
  predicted latent is not enough).
- **Camera noise (all learned models):** images are observed through `env/camera_noise.py` (per-pixel
  Gaussian noise of 3 gray levels and 1 % exposure jitter per frame), in training and in evaluation.
  The renderer is noise-free, and without noise a model can read changes far below one gray level.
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

## First closed-loop results and what changed (2026-11-29)

First evaluation in MuJoCo (100 test tables; noise-free images; planner reading the removal from the
decoded predicted latent). Score (standard error): C -0.85 (0.19), D 0.17 (0.11), G probe 0.06 (0.09),
H deep -0.13, I Bayes 0.37 (0.06), E oracle 0.88; no unsafe wipe in any setting.

- **Memory effect confirmed:** D - C = +1.0.
- **D only tied the probe rule and stayed below Bayes.** `scripts/analyze_eval.py` located the loss:
  1. first wipe of a new table too shallow: 1.55 cm vs. 2.10 cm for Bayes. Under the uniform prior the
     expected per-wipe objective is +0.05 at 1.55 cm and +0.14 at 2.10 cm (its maximum);
  2. later stains: D's depth tracks tau (key experiment 2: corr 0.94, error 0.13 cm), but the optimum of
     `J` sits at the edge of the removal sigmoid, where 0.13 cm too shallow gives 88 % removal instead
     of 95 %, which misses the 10 % stopping threshold and costs another wipe. First-wipe success on
     stains 2 / 3: D 70 % / 85 %, G 100 % / 100 % (it reuses a depth that worked), Bayes 79 % / 91 %.
  Common cause: a deterministic latent model predicts one *average* next state; while tau is uncertain
  the true outcome is close to all-or-nothing, and the removal read from the average state is not the
  expected removal. Fix: the outcome head, trained with BCE on the removal read from the images, whose
  minimizer is `E[r | z, d, h]`, which is exactly what the planner needs (J is linear in r). This is the
  usual reward head of latent world models (Dreamer, TD-MPC). The old planner is kept as setting
  `Ddec` for the ablation.
- **Key experiment 1 was too good to be true:** for tau_B = 13-16 N the 1 cm wipe removed < 0.5 %
  (a few pixels by one gray level), yet D kept deepening with tau_B like the oracle while Bayes levels
  off at 2.3 cm. D was reading sub-gray-level differences of the noise-free renders. Fix: camera noise.

- **Confounding by the logging policy (found after adding the outcome head).** With camera noise and the
  outcome head, check 3 of `scripts/train_world_model.py` still showed optimistic first-wipe
  predictions (D: r(1.5 cm) = 0.78 against 0.59 expected under the prior; planned depth 1.72 cm instead
  of 2.10 cm). Cause: the near_oracle data-collection schedule chooses its depth from the hidden tau,
  so at a given depth its wipes succeed more often than wipes on a table of unknown tau. In the
  development data, 40 % of first wipes near 1.5 cm come from that schedule, and the success rate
  there is 0.75 with it and 0.63 without it (prior expectation 0.59). World models are now trained on
  the increasing and random schedules only (`--exclude-schedules`, default `near_oracle`). The policies
  are unaffected: they are trained on oracle-relabeled actions.

- **Outcome head too smooth (found with `scripts/check_calibration.py`).** Second evaluation (camera
  noise, outcome head, no near_oracle data): D -0.61, D with the decode planner -0.25, Bayes 0.37; D
  lost on stains 2 and 3 (first-wipe success 40 % / 31 % vs. Bayes 79 % / 91 %). Without noise, even a
  "failed" wipe (0.3 % vs. 0.02 % removed) revealed tau exactly, which inflated the first evaluation;
  with noise a failure only bounds tau, and calibration under uncertainty decides. Against the Bayes
  posterior given the same history, D's MLP head was right at the Bayes depth but too optimistic
  0.3 cm shallower (+0.05 to +0.11, in every history group), so it planned too shallow; the real MuJoCo
  removal matches the Bayes response curve (MAE 0.002), so the reference is not at fault. A plain MLP
  smooths the steep step of removal vs. depth. The head now predicts a distribution over the depth the
  wipe needs and reads the removal as its CDF: monotone in depth, exact for a sharp step, posterior-like
  when uncertain.
- **Required-depth head: result, and what the head sees.** With the CDF head, the shallow-side bias
  with history fell to about +0.02 (from +0.05 to +0.08) and the regret on a new stain halved (0.078 to
  0.038). Without history, however, the planned first depth spread +-0.43 cm over states that all call
  for 2.10 cm (regret 0.091). Every training stain belongs to one table, so a head that sees the current
  latent can memorize the training tables' tau from their stain shapes. The head now sees the history
  only (model C's head becomes one learned distribution, the prior); `--head-sees-latent` restores the
  latent input for the ablation, and training prints the head's train / validation BCE.
- **Third evaluation and distribution shift.** History-only head: C -0.03 (the learned prior, always
  2.20 cm), D -0.39, D decode 0.10, G 0.06, Bayes 0.37. Offline (`check_calibration.py`) D's regret was
  0.013 / 0.041 / 0.036 per wipe (no history / after failure / new stain), but replaying its own
  closed-loop decisions (`closed_loop_regret.py`) gave 0.013 / 0.129 / 0.102 (new stain after a stain
  that needed more than one wipe; it then finished only 22 % of stains in one wipe, Bayes 100 %). The
  planner aims at the edge of the removal step, so its misses are near-misses with partial removal,
  and the histories it creates are rare in the logged data; the planner is most wrong there. Remedy:
  data aggregation. `scripts/collect_on_policy.py` lets D choose the depths (with exploration noise),
  and `train_world_model.py --extra-data` adds those episodes to training. D's choices depend only on
  what it observes, so this data is not confounded.
- **Fourth evaluation, after one round of data aggregation** (600 on-policy episodes): C -0.56 (0.20),
  D 0.27 (0.08), D decode 0.43 (0.08), G 0.06, Bayes (greedy) 0.37, E 0.88. D's closed-loop regret
  against Bayes fell to 0.000 / 0.034 / 0.013 / 0.037 (no history / after failure / new stain after a
  failure / new stain after one-wipe successes), from 0.013 / 0.129 / 0.102 / 0.062. The memory effect
  (D - C) is large again. D decode scores above the Bayes reference because that reference is greedy
  in `J`, which ignores the stopping rule (see the next point): the decode planner errs deep on new
  stains (one-wipe success 89 % / 95 % on stains 2 / 3, Bayes 79 % / 91 %), which the stopping rule
  rewards. The Bayes reference is therefore "Bayes-greedy", not an upper bound for the episode score.
- **Paired differences and key experiment 1 over 20 stains (fourth evaluation).** On the same 100
  tables: D - C +0.83 (0.15), D decode - C +0.99 (0.14), D - G +0.21 (0.05), D decode - G +0.37 (0.05),
  D - Bayes-greedy -0.10 (0.05), D decode - Bayes-greedy +0.06 (0.05), D decode - D +0.16 (0.05).
  Key experiment 1, mean d2 over 20 stains per tau_B (standard error <= 0.04 cm): D 1.76 1.87 2.04 2.22
  2.40 2.49 2.50 cm for tau_B = 10..16 N, oracle 1.79 1.93 2.07 2.21 2.34 2.48 2.62, Bayes-greedy 1.95
  2.25 2.30 2.30 ... (saturates). D still separates tau_B = 13-16 N, where the 1 cm wipe removed 0.4 % to
  0.02 %. Under the camera noise model this information is really in the images: a 0.4 % fading darkens
  thousands of stain pixels by about half a gray level, and averaging over them beats pixel noise of 3
  levels; exposure jitter is a global gain that the stain / background ratio cancels. The Bayes
  reference reads the outcome with noise 0.03 and cannot. A real camera (uneven, changing lighting;
  registration jitter) would likely hide it; testing that is a robustness extension.
- **Diffusion Policies A and B (decided 2026-11-29).** DDPM over the normalized depth (50 steps, cosine
  schedule; MLP denoiser), on the same frozen encoder and, for B, the same history features as D. Labels:
  the oracle depth of the table (oracle relabeling, as agreed). Without tau, imitation learns the
  distribution of the oracle depth given what the policy sees: the prior over tables for A, the posterior
  for B, so one sample is a posterior-sample decision. Evaluated both ways: one sample per decision
  (standard Diffusion Policy; settings A, B) and the mean of 16 samples (Amean, Bmean). Like the world
  model's outcome head, the policies condition on the history only, not the current latent (memorization
  of training tables; the oracle label depends on nothing else in the image); `--sees-latent` is the
  ablation. Training data: the same as the world models (no near_oracle episodes, whose logged depths
  carry tau and would be copied by a history policy; plus the on-policy episodes).
- **Fifth evaluation: the full 2x2** (same 100 tables; score, standard error): A -0.51 (0.15), A mean16
  -0.70 (0.21), B 0.44 (0.07), B mean16 0.48 (0.07), C -0.56 (0.20), D 0.27 (0.08), D decode 0.43 (0.08),
  G 0.06, Bayes-greedy 0.37. Paired: B - A +0.95 (0.10), B mean16 - A mean16 +1.18 (0.15), D - C +0.83
  (0.15), D decode - C +0.99 (0.14): memory helps both families. D - B -0.18 (0.05), D - B mean16 -0.22
  (0.05), D decode - B mean16 -0.05 (0.04, not significant), B mean16 - Bayes-greedy +0.11 (0.03).
  Where they differ: on a new table B's first wipe is the mean oracle depth (about 1.8 cm), shallower than
  the J-optimal 2.10 cm that D picks, so B needs more wipes on stain 1 (1.42 vs. 1.22); on stains 2 and 3
  B cleans 85-99 % of stains with one wipe (D 67-76 %) and its closed-loop regret against Bayes-greedy is
  0.003-0.007 after failures. B shows no distribution-shift problem (it was not trained on its own
  states). The oracle labels (95 % removal) aim a margin above the edge of the removal step and match
  the stopping rule, whereas D's planner maximizes the myopic per-wipe J; that explains much of the gap.
  Key experiment 1 (one stain per tau_B): B mean16 1.77 1.88 2.03 2.31 2.32 2.30 2.35, i.e. it follows
  the oracle where the first wipe removed something and levels off like Bayes where it did not.
  A world model's distinct advantage is that the objective can change at test time without retraining;
  that is the next experiment.
- **Test-time objective change (implemented 2026-11-29).** `evaluate.py --f-max` / `--lambda-force`
  change the safety limit / force price for the planners, the references, the safety clipping and the
  score, without retraining (env/task.py reads CAW_F_MAX / CAW_LAMBDA_FORCE at import; objective.json
  next to the results lets the analysis scripts use the same values). New reference F: knows tau and
  maximizes J under the current objective (a planner with a perfect model); E stays the fixed 95 %
  demonstrator that labels the policies, clipped to the limit. A quick analytic preview with the
  measured response curve (2000 tables; E / F / Bayes-greedy): F_max 22 N +0.91 / +0.91 / +0.38;
  20 N unchanged; 18 N +0.66 / +0.76 / +0.31; 16 N +0.04 / +0.63 / +0.29; 14 N -0.74 / +0.46 / +0.22.
  Under a lower limit the hardest tables can no longer be cleaned within it, and the right choice is to
  leave them (a near-zero wipe) instead of wiping at the limit again and again, which only a planner
  that knows the new limit does. A higher force price (lambda 0.08) is not a clean test yet: there the
  myopic per-wipe J puts the optimum (91 % removal) right at the 10 % stopping threshold, and
  Bayes-greedy (-0.36) falls below the fixed demonstrator (-0.28; F -0.04). Main test: F_max = 16 N.
- **Result with F_max = 16 N** (same 100 tables; no model retrained): B -0.26, B mean16 -0.28, D -0.26,
  D decode -0.05, E -0.03, F +0.58, Bayes-greedy +0.26. F - E +0.60 (0.14): adapting to the new limit is
  worth a lot. Under the original objective D decode - B mean16 was -0.05 (0.04); now +0.22 (0.06),
  and D - B mean16 went from -0.22 (0.05) to +0.02 (0.05): the planners gain on the policies when the
  objective changes (`compare_objectives.py` gives the paired difference in differences). They stay far
  below Bayes-greedy (D decode -0.31, D -0.51): on the hardest tables (tau 13-16 N, score -2.4 to -2.7
  vs. -0.9 for Bayes) they keep wiping at the limit after a failure, about 0.7-0.8 cm deeper than Bayes,
  which gives up with a near-zero wipe. That needs accurate predictions for repeated wipes at a depth
  that has already failed, a situation the training data (collected under the 22 N limit, where the
  next wipe after a failure was usually deeper) barely contains.
- **Difference in differences, 22 N -> 16 N** (`compare_objectives.py`, 100 paired tables): the change of
  D - B is +0.18 (0.06), D - B mean16 +0.24 (0.06), D decode - B +0.22 (0.08), D decode - B mean16
  +0.27 (0.07); Bayes-greedy - B mean16 +0.65 (0.14). A planner with an exact model gains 0.65 on the
  policy when the limit changes; the learned world models realize about 0.24-0.27 of it (roughly 40 %),
  and lose the rest on the hardest tables (D - Bayes-greedy changes by -0.41 (0.11), D decode by -0.37
  (0.09)).
- **Result with F_max = 14 N** (same tables, no retraining): B -1.05, B mean16 -1.03, D -0.41, D decode
  -0.27, E -0.93, F +0.33, Bayes-greedy +0.08. Scores across limits 22 / 16 / 14 N: B mean16 +0.48 /
  -0.28 / -1.03; D +0.27 / -0.26 / -0.41; D decode +0.43 / -0.05 / -0.27; Bayes-greedy +0.37 / +0.26 /
  +0.08. The tighter the limit, the larger the planners' lead over the policies (D decode - B mean16:
  -0.05, +0.22, about +0.76). At 14 N the world models do give up on hopeless tables: in key experiment
  1 (one stain per tau_B), D and D decode switch to a near-zero wipe for tau_B >= 13 N, as the greedy
  oracle F does, while B keeps wiping at the limit (1.75 cm).
- **Difference in differences, 22 N -> 14 N**: change of D - B +0.82 (0.14), D - B mean16 +0.84 (0.14),
  D decode - B +0.79 (0.15), D decode - B mean16 +0.81 (0.14); Bayes-greedy - B mean16 +1.22 (0.17).
  The learned world models realize about two thirds of the exact-model gain at 14 N (about 40 % at
  16 N); relative to Bayes-greedy they still lose 0.38 (0.08) / 0.41 (0.07).
- **Key experiment 1 with the policies (20 stains per tau_B, default objective).** Mean d2 (cm) for
  tau_B = 10..16 N: B 1.76 1.85 2.06 2.22 2.34 2.38 2.38; B mean16 1.79 1.91 2.10 2.23 2.39 2.43 2.43;
  D 1.76 1.87 2.04 2.22 2.40 2.49 2.50; oracle 1.79 1.93 2.07 2.21 2.34 2.48 2.62; Bayes-greedy 1.95 2.25
  2.30 (flat); C 1.95 (flat); G 1.50 (flat). Both history models follow the oracle within about
  0.05 cm up to 14 N and level off only at 15-16 N, so the policy also reads the sub-percent fading
  (see the camera-model note above); the models without history cannot react. A's row is not
  informative: its samples ignore the images, and the sampling seed depended on tau_B only, so all 20
  repeats drew the same sample (fixed: the seed of key experiment 1 now includes the stain).
- **Planning objective (noted, not changed).** The per-wipe `J` ignores the 10 % stopping rule: 88 %
  removal scores almost like 95 % but costs another wipe. In a quick analytic simulation, Bayes scores
  0.38 with greedy `J` and 0.46 with a penalty of 0.5 x the force of a retry times P(not finished);
  a penalty of 1.0 is too cautious (0.35). Would need the same change for every planner.

## Physics cache (2026-11-30)

Profiling (Yanchuan) showed a wipe takes about 5-6 s on one core, of which `mj_step` is only ~13 %;
the rest is Python (impedance controller ~49 %, stain accumulation ~13 %, contact reading ~11 %).
Without physical parking the physics of a wipe depends on the depth only: same reset state, same
path, the stain only records force and contact time, and `tau` enters only the removal sigmoid after
the wipe (verified: same depth with different `tau`, stains or a preceding wipe gives bit-identical
force grids). `env/physics_cache.py` therefore runs one MuJoCo wipe per depth on a 0.1 mm grid (301
wipes, 2.2 min on 14 workers) and interpolates between neighbouring depths; the removal rule, the
statistics and the rendering are the same code as before. Checks:

- `scripts/check_physics_cache.py` (same seeds, cache vs. MuJoCo): wipes at grid depths 20/20
  bit-identical; between grid depths max error 4.7e-4 in removed fraction, 0.007 N in mean force,
  0.09 N in the 0.5 s peak force; 40 episodes with the data-collection schedules: identical wipes in
  40/40, episode score difference mean 1.1e-4, max 4.9e-4. 5.96 s vs. 2.2 ms per wipe.
- 22 N evaluation rerun with the cache (`runs/eval_cached`, 0.6 min instead of 35-50 min) vs. the
  MuJoCo evaluation `runs/eval`, paired by table: C, D, Ddec, G, I (depths on the planners' grid)
  identical on 100/100 tables. The policies choose continuous depths, so one interpolated wipe changes
  the images they see and their later samples; their mean scores differ by -0.003 (A), -0.005 (Amean),
  -0.007 (B), -0.004 (Bmean), each within 1.3 standard errors of the paired difference, against the
  method differences of 0.2 and more that the conclusions rest on.

Consequence for the report: in all experiments MuJoCo acts as a fixed table from depth to per-cell
contact force; the hidden `tau` acts only through our removal rule. The conclusions are about
inferring `tau` from images of action outcomes; they do not rest on the contact dynamics themselves,
which also makes the simulator choice (Isaac vs. MuJoCo) immaterial. The demos (`physical_park=True`,
`scripts/watch_episode.py`) still simulate every wipe.

## Spatial task: tau map and depth per patch (started 2026-11-30)

Why. In the task above the hidden state is one number and the action is one number, so the problem
reduces to inferring `tau` from a few (depth, removed fraction) pairs. The outcome head and the policy
only use the history, and of the images only the scalar "fraction removed" matters: the spatial
content of the images plays no role in the decision. For a visual world model that is the wrong test
bed. The spatial task makes the image necessary in three places: where the stain is (which patches
to wipe at all), where it resisted (which region is hard), and what the next image will look like
(the world model predicts a spatial outcome, not a number).

Design (`env/patch_env.py`, defaults in parentheses):

- **Hidden tau map.** The table is split into 2-3 regions with straight boundaries (Voronoi cells of
  random points), each with its own `tau ~ U(4, 16) N`. The map belongs to the table and is shared by
  the three stains, so what one stain reveals about a region pays off on the next.
- **Action = depth image.** 6 lines x 3 segments = 18 patches, one depth each; 0 skips the patch.
- **Independent strokes.** Each patch is wiped by its own stroke from the reset arm state: approach,
  press, slide along the patch, lift. With a continuous zig-zag and per-line depths, the force in
  the middle of a line follows its own depth (mean difference <= 0.03 N) but differs by up to 6.8 N
  within ~3 cm of the line ends, where the depth changes while the pad stays pressed; independent
  strokes avoid this, and their physics depends on (patch, depth) only, so it can be cached exactly.
- **Only sliding counts** toward a cell's force and contact time (otherwise each stroke leaves an
  under-cleaned disk where the force was still ramping up during the press). **Brief contact counts
  less**: a stroke's removal in a cell is scaled by a ramp of its contact time (0 below 0.05 s, full
  from 0.25 s; about 1 s under the middle of the pad). Cells grazed by the rim of the pad for a few
  hundredths of a second had a pass-averaged force made of a handful of samples of an oscillating
  signal (differences above 0.5 N between neighbouring depths, against <= 0.3 N elsewhere); a hard
  contact-time threshold instead of the ramp made cells flip in and out between neighbouring depths.
- **Each stroke is its own pass** of the removal rule with the cell's `tau`. Strokes stop 1.5 cm
  before inner patch boundaries; the round pad still covers every cell (0 of 14400 stain-area cells
  without a full-strength stroke), 66 % of the cells are wiped by one stroke and 34 % by two (line
  overlap 1.2 cm, stroke ends). On a uniform table with all patches at one depth this removes somewhat more than the zig-zag
  did near the threshold (e.g. `tau` = 12 N, 1.5 cm: 0.38 vs. 0.28) at the same force (11.1 N).
- **Cost.** Force of an action = sum of the strokes' mean sliding forces / number of patches, so a
  uniform action costs what the zig-zag wipe did and skipping patches saves in proportion.
- **Larger stains** (union of 2-3 blob clusters, about 20 % of the workspace): 98 % of them lie on
  two or three tau regions.
- **Physics cache** (`env/patch_cache.py`): 18 x 301 strokes; exact on grid depths, interpolated
  between. `scripts/check_patch_env.py` compares it with MuJoCo.

Episode (`env/patch_task.py`): one table, three spills, up to 4 wipes per spill, stop below 10 %
left; score = spills cleaned - lambda * total force. Reference deciders without learning
(`scripts/patch_references.py`): oracles that know the tau map (per patch: maximize J, or the 95 %
depth), probe-and-deepen per patch with perfect knowledge of where the stain is (with and without
memory across spills), and the deepest safe depth on the stained patches or on every patch.

Reference results (200 test tables, 0.1 mm cache, F_max 22 N, lambda 0.05; score max 3):

| reference | knows | score | cleaned / spill | wipes / spill | strokes / wipe | total force |
|---|---|---|---|---|---|---|
| oracle (max J) | tau map, stain | +2.111 +- 0.01 | 0.964 | 1.00 | 6.8 | 15.6 N |
| oracle (95 %) | tau map, stain | +1.879 +- 0.02 | 0.973 | 1.00 | 9.1 | 20.8 N |
| probe + memory | stain | +1.489 +- 0.03 | 0.968 | 1.57 | 8.0 | 28.3 N |
| probe and deepen | stain | +1.152 +- 0.05 | 0.974 | 2.02 | 8.0 | 35.4 N |
| deep, stained patches | stain | +1.400 +- 0.01 | 0.998 | 1.00 | 9.1 | 31.9 N |
| deep, every patch | nothing | -0.167 +- 0.00 | 0.999 | 1.00 | 18.0 | 63.3 N |

Paired differences on the same tables: seeing where the stain is +1.567 +- 0.013 (deep on stained
patches vs. everywhere); naive per-patch probing is WORSE than always pressing deep on the stained
patches, -0.247 +- 0.053 (starting at 1.5 cm fails on most patches and every retry costs another
stroke); memory across spills +0.337 +- 0.023; knowing tau +0.622 +- 0.024 over probe + memory and
+0.71 over pressing deep. So a learned model has to beat +1.40 (no inference at all) and has about
0.7 to gain, and a per-patch rule does not get there: the gain must come from generalizing over a
region (one patch's outcome says something about its neighbours and about the next spill there).
The oracles never need a second wipe; the probing references use up to three, so four wipes per
spill are enough. Cache check on the same machine: grid depths 12/12 bit-identical; continuous
depths max error 1.1e-3 in removed fraction and 0.105 in a single cell's stain (0.64 before the
contact-time ramp); 8.96 s vs. 4.0 ms per action.

Data collection (`env/patch_dataset.py`, `scripts/generate_patch_dataset.py`): schedules probe 40 %,
random 30 % (random subsets of all patches at random depths), uniform 15 %, near_oracle 15 %
(excluded where the action would give tau away); every wipe is labelled with both oracle actions
for its state.

Spatial encoder (`scripts/train_patch_encoder.py`, 4000 episodes, 20 epochs, noisy camera, 400 unseen
tables): image -> 16 x 32 x 32 latent map -> decoded stain mask. Mask MAE 0.0013 (0.014 on stained
pixels); stain amount per patch, as a share of the frame's stain, MAE 0.0043; removed fraction per
patch read from the images vs. truth over 17831 patch-wipes: MAE 0.0079, correlation 0.9987.
"Patch holds at least 1 % of the frame's stain": agreement 0.965, with 9 % of such patches missed
and 0.1 % of clean patches flagged; the oracle itself skips patches below about 3 % (the stroke
costs more than it removes), so the planner does not depend on that threshold.

World model (`learning/patch_world_model.py`): inputs on the latent grid are the current latent, the
action drawn as depth planes, and a memory map pooled over the evidence maps of all past wipes on
the table; output is the next latent, decoded to the predicted stain mask. The planner applies the
oracle's per-patch rule to the predicted next frame.

First world models (`scripts/train_patch_world_model.py`, 24656 training wipes, 20 epochs; C 7.6 min,
D 28 min on an RTX 5060). Offline, on 400 unseen tables (all schedules; the near_oracle wipes in the
validation set inflate the validation errors, a like-for-like split was added afterwards):

| next-frame error (stain left per patch / stain before) | no change | C | D |
|---|---|---|---|
| no history (first wipe of the table) | 0.550 | 0.175 | 0.176 |
| later wipes on the first spill | 0.478 | 0.093 | 0.028 |
| wipes on spills 2-3 | 0.545 | 0.123 | 0.027 |
| same three rows on training tables | | 0.082 / 0.053 / 0.060 | 0.080 / 0.023 / 0.018 |

Planner vs. the oracle on 300 validation states: same wipe/skip choice on 98.1 % (C) and 99.1 % (D)
of the patches; mean absolute depth difference on shared patches 0.36 cm (C) and 0.16 cm (D), and
with history 0.28-0.38 cm (C) vs. 0.09-0.10 cm (D). Without history both are at about 0.40 cm.
Open: how much of the train / validation gap is memorized tables.

First closed-loop results (`scripts/evaluate_patch.py`, 200 test tables, noisy camera, F_max 22 N,
lambda 0.05; identical on a rerun):

| setting | score | cleaned / spill | wipes / spill | strokes / wipe | total force |
|---|---|---|---|---|---|
| C (world model, no history) | +1.915 +- 0.02 | 0.937 | 1.28 | 5.5 | 17.9 N |
| D (world model + spatial memory) | +2.022 +- 0.01 | 0.947 | 1.12 | 6.2 | 16.4 N |
| oracle (max J) | +2.111 | 0.964 | 1.00 | 6.8 | 15.6 N |
| probe + memory | +1.489 | 0.968 | 1.57 | 8.0 | 28.3 N |
| deep, stained patches | +1.400 | 0.998 | 1.00 | 9.1 | 31.9 N |

Paired: D - C +0.108 +- 0.006 (z 18.8); D - deep +0.623 +- 0.014; D - probe + memory +0.533 +- 0.024;
oracle - D +0.089 +- 0.004; C - deep +0.515 +- 0.016. By spill: on the first spill C and D are equal
(cleaned 0.936 / 0.935, wipes 1.27 / 1.28); on spills 2 and 3 D cleans more (0.952, 0.955 vs. 0.934,
0.940) with fewer wipes (1.06, 1.02 vs. 1.32, 1.24). So D closes 87 % of the gap between no inference
(+1.40) and the oracle (+2.11), C 72 %; the memory is worth 0.11, all of it after the first spill.
The effect of memory is much smaller than in the one-dimensional task (+0.95 there): a model without
history can already see in the current image where the stain is and where it resisted, and with the
force cost shared over 18 patches, pressing somewhat too deep is cheap. Next: the scalar-memory
ablation Ds, and the same evaluation under changed objectives (lower safety limit, higher force price).

Decision (2026-11-30, both authors): keep this setting (invisible tau regions) for now. A variant
where the regions are visible table materials with hidden thresholds was prototyped on the branch
`table-materials` (it answers the objection that one table should have one coefficient, and makes
perception and appearance-based generalization part of the task) and is not merged.

Diffusion Policies (`learning/patch_policy.py`, `scripts/train_patch_policy.py`): A (no history) and
B (spatial memory, same memory architecture as D, trained with the policy) output the 18 depths
directly. Per-patch features are pooled from a convolutional feature map of the current latent (and
the memory map); the denoiser is a small transformer over the 18 patch tokens. Labels are the
oracle_J actions; near_oracle episodes are excluded. Evaluated with one sample (A, B) and with the
per-patch median of 8 samples (Amed, Bmed).

### Results of the spatial 2 x 2 (2026-11-30, 200 test tables, noisy camera, no retraining across objectives)

Episode score (max 3); standard errors 0.01-0.07, paired differences below.

| setting | F_max 22 N | 16 N | 14 N |
|---|---|---|---|
| A  Diffusion Policy | +1.792 | +1.674 | +1.247 |
| B  Diffusion Policy + spatial memory | +2.004 | +1.860 | +1.380 |
| C  world model | +1.915 | +1.799 | +1.398 |
| D  world model + spatial memory | +2.022 | +1.897 | +1.587 |
| Ds world model + scalar memory (ablation) | +1.908 | +1.810 | +1.485 |
| Amed / Bmed (median of 8 samples) | +1.808 / +2.010 | +1.715 / +1.866 | +1.319 / +1.398 |
| oracle (max J, knows the tau map) | +2.111 | +1.955 | +1.630 |
| oracle (95 %) | +1.879 | +1.554 | +0.809 |
| probe + memory | +1.489 | +1.263 | +0.671 |
| deep on stained patches (no inference) | +1.400 | +1.437 | +0.761 |
| deep on every patch (no vision) | -0.167 | -0.302 | -1.756 |

| paired difference | 22 N | 16 N | 14 N |
|---|---|---|---|
| B - A (memory, direct policy) | +0.212 +- 0.016 | +0.186 +- 0.014 | +0.133 +- 0.009 |
| D - C (memory, world model) | +0.108 +- 0.006 | +0.099 +- 0.006 | +0.189 +- 0.017 |
| D - B (world model vs. policy, both with memory) | +0.018 +- 0.005 | +0.037 +- 0.006 | +0.207 +- 0.022 |
| D - Bmed | +0.012 +- 0.005 | +0.031 +- 0.005 | +0.189 +- 0.022 |
| C - A (world model vs. policy, no memory) | +0.123 +- 0.015 | +0.124 +- 0.015 | +0.151 +- 0.014 |
| D - Ds (spatial vs. scalar memory) | +0.114 +- 0.006 | +0.087 +- 0.005 | +0.102 +- 0.007 |
| Ds - C (scalar memory vs. none) | -0.006 +- 0.007 | +0.012 +- 0.007 | +0.087 +- 0.016 |
| oracle - D | +0.089 +- 0.004 | +0.058 +- 0.003 | +0.043 +- 0.003 |

What the numbers say:

1. Memory matters for both families (B - A +0.21, D - C +0.11 at 22 N), and it acts where it should:
   on the first spill the models with and without memory are equal, on spills 2-3 the memory models
   need about one wipe per spill (B 1.12 / 1.03, D 1.06 / 1.02; A 1.57 / 1.58, C 1.32 / 1.24).
2. The memory has to be spatial. With the history reduced to the depths and one removed fraction
   per wipe (Ds), the closed-loop score is that of no memory at all (Ds - C -0.006 +- 0.007 at 22 N,
   +0.012 +- 0.007 at 16 N); the image memory is worth +0.11 over it. Offline Ds sits in between
   (next-frame error with history 0.066-0.084, against C 0.093-0.123 and D 0.028).
3. Under the training objective the direct policy with memory is almost as good as the world model
   (D - B +0.018, z 3.8). When the objective changes at test time the world model pulls ahead:
   +0.037 at 16 N and +0.207 at 14 N (z 9.4). At 14 N the policy keeps wiping regions it can no
   longer clean within the limit (2.24 wipes per spill, 31 % of spills use all four, 21.6 N) while
   the planner gives up on them (1.35 wipes, 5 %, 13.1 N) and reaches 97 % of the oracle's score.
4. Without memory the world model is better than the policy at every limit (C - A +0.12 to +0.15).
5. D closes 87 % of the gap between no inference (+1.40) and the oracle (+2.11) at 22 N; B 85 %,
   C 72 %, A 55 %.

Offline checks (unseen tables, training schedules). Policies vs. the oracle on 600 states, mean
absolute depth difference on shared patches: with history B 0.10 cm (one sample), 0.08-0.09 cm
(median); A 0.31-0.42 cm; without history all about 0.40-0.49 cm. Denoising loss train / validation:
A 0.0434 / 0.0459, B 0.0215 / 0.0236.

Memorized tables (open). With the near_oracle wipes removed from the validation set, the world
models' next-frame error on the first wipe of a table, where nothing is known about tau yet, is
0.184 (C), 0.183 (D), 0.188 (Ds) on validation tables against 0.082, 0.079, 0.083 on training tables.
So the gap is not an artefact of the schedules: the models recognize training tables from the stain
and recall their tau. With history the gap is small for D (0.028 vs. 0.018-0.023). Whether this
costs closed-loop score on new tables is not known; more training tables would test it.

### Pixel-space dynamics comparison (2026-12-01)

The narrow question is whether predicting the next state in a compact spatial latent map helps
contact adaptation relative to predicting the next RGB image. This compares D against P on the
same spatial wiping task. D predicts a 16 x 32 x 32 latent map; P predicts a 3 x 128 x 128 RGB
frame. P is a residual convolutional model with 1.685 million parameters; D has 1.733 million.
Both have the same spatial action-outcome memory architecture. P's history still passes through
the frozen encoder, so the experiment isolates the *dynamics prediction space* rather than
testing a fully pixel-only system.

Both models use the same 4000 generated episodes, episode-level train/validation split (3600/400
tables), 24656 training wipes after excluding `near_oracle`, two matched camera-noise draws per
frame, batch size 64, 20 epochs, seed 0, frozen stain-mask reader, action grid, and per-patch
planner. D minimizes mask BCE plus 0.1 times normalized-latent MSE; P minimizes mask BCE plus
RGB MSE. The auxiliary reconstruction losses therefore measure different output spaces. Offline
error is the absolute error in predicted stain left, summed over patches and divided by stain
before the wipe. Closed-loop scores are paired by test table, with camera noise enabled.

Freshly regenerated weights and data on an RTX A6000:

| Validation next-frame error, unseen tables, training schedules | D: latent | P: RGB |
|---|---:|---:|
| First wipe of the table, no action-outcome history (350 wipes) | 0.180 | 0.175 |
| Later wipes on the first spill (627 wipes) | 0.028 | 0.026 |
| Wipes on spills 2-3 (1802 wipes) | 0.028 | 0.025 |
| All 2779 wipes | 0.047 | 0.045 |

Closed loop on the **same 200 unseen test tables** at each force limit. Models were trained once at
22 N and were not retrained when the test-time limit changed:

| Episode score (max 3) | 22 N | 16 N | 14 N |
|---|---:|---:|---:|
| D, fresh latent rerun | +2.020 | +1.881 | +1.579 |
| P, RGB dynamics | +2.025 | +1.904 | +1.589 |
| Paired P - D, mean +- standard error | +0.005 +- 0.004 | +0.022 +- 0.003 | +0.010 +- 0.002 |
| Approximate 95% interval for paired difference | [-0.002, +0.012] | [+0.016, +0.029] | [+0.006, +0.014] |

At 22 N the score difference is indistinguishable from zero across these test tables. At 16 and
14 N P has a small positive paired difference. P uses fewer wipes per spill (1.11 / 1.25 / 1.29
against D's 1.26 / 2.00 / 1.70 at 22 / 16 / 14 N); D and P have similar force and cleaned share.
Training 20 epochs took 6.8 minutes for D and 14.9 minutes for P on this machine. In the 22 N
closed-loop evaluation, 200 episodes took about 0.5 minutes for D and 1.3 minutes for P. These
timings include the surrounding data and simulator work, not only network inference.

Conclusion for the professor's question: this experiment does **not** justify choosing latent
dynamics on the ground of higher wiping score. RGB prediction was competitive and slightly better
under the tighter test-time limits. A narrower justification for the latent choice is lower compute
and a smaller predicted state, while preserving essentially the same closed-loop result in this
setting. The 95% intervals quantify variation across test tables for one training seed; they do
not measure variation across training runs. The two auxiliary reconstruction losses also differ,
and both models still use a latent history encoder and a frozen latent-based stain reader. These
limits preclude a general claim that one representation is universally better.

Reproduction: `scripts/train_patch_encoder.py`, `scripts/train_patch_world_model.py --models D`,
`scripts/train_patch_pixel_world_model.py`, then `scripts/evaluate_patch.py` with settings D and P
on 200 tables and limits 22, 16 and 14 N. The paired per-table results are committed in
`results/pixel_vs_latent_fmax{22,16,14}.json`, and P's offline metrics in
`results/pixel_offline_metrics.json`. Raw checkpoints remain in `runs/patch_wm_D/` and
`runs/patch_pixel_wm_P/` (ignored by Git).

Earlier plan: the same 2 x 2 (policy / world model, without / with history) with image-in,
image-out models; an added ablation where the history carries only the scalar removed fraction
(the current design) against the image history, which measures what vision contributes; the
test-time objective change. The one-dimensional task above stays in the report as the pilot study
with exact references (oracle, Bayes).

## Order of work

1. Toy (non-image) check: scalar version of world model + history and of the policy, using the
   privileged scalars in the dataset, to validate the idea and the cost before image models.
2. Image encoder and history encoder; latent world model with a stain-mask decoder; planner.
3. Diffusion Policy with and without history (oracle-relabeled).
4. 2 x 2 + reference points; key experiment.
5. Extensions: pixel-space world model (why latent rather than pixel), inverse dynamics
   regularization, broader generalization (appearance, unseen `tau`).
