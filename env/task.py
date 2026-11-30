"""Task-level constants agreed in step 8 (2026-11-28).

TAU_RANGE   hidden cleaning thresholds used for training and evaluation tables (N). Every tau in this
            range can be removed to >= 95 % in one wipe without exceeding F_MAX.
F_MAX       safety limit on the 0.5 s moving-average contact force (N), checked with
            info["max_avg_force"]. A wipe above it counts as unsafe; with the current controller and
            sponge this happens for depths beyond about 2.88 cm.
LAMBDA_FORCE  force cost in the planning objective J = removal - LAMBDA_FORCE * mean_force (per N).
            At 95 % removal the removal curve gains about 0.05 per extra newton, so this value puts the
            optimum of J near "remove about 95 % with just enough force".
DEPTH_RANGE commanded depths the policies and planners may choose from (m).
Episode structure (2026-11-28): one table (one tau) and N_STAINS stains that appear one after another;
each stain gets at most MAX_WIPES_PER_STAIN wipes and is done when less than CLEAN_THRESHOLD of it is
left. The action-outcome history carries over from stain to stain, so what the robot learns about the
table on earlier stains can be used on later ones.
episode_score  evaluation metric for a whole episode: total stain cleaned (sum over stains of the
            cleaned fraction) minus LAMBDA_FORCE * total force. Summing the per-wipe J instead would
            double count: J measures removal relative to the stain left before each wipe, so two partial
            wipes would score more than one complete wipe.
CLEAN_THRESHOLD  shared stopping rule: once less than this fraction of the initial stain is left (visible
            in the image), every setting stops wiping. Without it, J (which counts the fraction of the
            *current* stain removed) would keep rewarding full-force wipes of an almost clean table.

Test-time objective changes: F_MAX and LAMBDA_FORCE can be overridden with the environment variables
CAW_F_MAX and CAW_LAMBDA_FORCE, read once at import (scripts/evaluate.py sets them from --f-max and
--lambda-force before importing anything else, so every module and worker process sees the same values).
Models are never retrained for such a change: the world-model planners and the Bayes / oracle references
use the new values, the policies stay as trained (their depths are clipped to the new safety limit).

The oracle (which knows tau) uses the single-wipe 95 % depth d95(tau) measured by scripts/check_env.py
(d95 = 0.96, 1.23, 1.49, 1.77, 2.07, 2.35, 2.63 cm for tau = 4, 6, ..., 16 N). It is linear in tau:
d95 = ORACLE_SLOPE * tau + ORACLE_INTERCEPT, with residuals below 0.02 cm.
"""
import os

TAU_RANGE = (4.0, 16.0)
F_MAX = float(os.environ.get("CAW_F_MAX", 22.0))
LAMBDA_FORCE = float(os.environ.get("CAW_LAMBDA_FORCE", 0.05))
DEPTH_RANGE = (0.0, 0.03)
CLEAN_THRESHOLD = 0.10
N_STAINS = 3
MAX_WIPES_PER_STAIN = 3
ORACLE_SLOPE = 0.0013982      # m/N
ORACLE_INTERCEPT = 0.003875   # m


def oracle_depth(tau: float) -> float:
    """Smallest depth (m) that removes about 95 % of the stain in one wipe, knowing tau."""
    d = ORACLE_SLOPE * tau + ORACLE_INTERCEPT
    return min(max(d, DEPTH_RANGE[0]), DEPTH_RANGE[1])


def planning_objective(removed_fraction: float, mean_force: float) -> float:
    """J = removal - lambda * force, for one wipe."""
    return removed_fraction - LAMBDA_FORCE * mean_force


def is_unsafe(max_avg_force: float) -> bool:
    return max_avg_force > F_MAX


def episode_score(cleaned_per_stain, total_force: float) -> float:
    """Episode metric: sum of cleaned fractions over the stains minus lambda * total force (N)."""
    return float(sum(cleaned_per_stain)) - LAMBDA_FORCE * float(total_force)


# Calibrated depth -> force relation of a full zig-zag wipe (linear fit to scripts/check_env.py). The robot
# knows it from its own controller stiffness and pad calibration, so planners may use it; it is not force
# sensing during the task. The 0.5 s peak force is about PEAK_MARGIN above the pass-averaged force.
SLIDE_STIFFNESS = 726.5   # N/m
SLIDE_OFFSET = 0.19       # N
PEAK_MARGIN = 0.75        # N


def nominal_force(depth):
    """Calibrated pass-averaged force (N) of a wipe at depth (m); works on numbers and numpy arrays."""
    return SLIDE_STIFFNESS * depth + SLIDE_OFFSET


def predicted_unsafe(depth):
    """True where the calibrated 0.5 s peak force of a wipe at this depth would exceed F_MAX."""
    return nominal_force(depth) + PEAK_MARGIN > F_MAX
