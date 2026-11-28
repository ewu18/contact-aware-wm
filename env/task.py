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
CLEAN_THRESHOLD  shared stopping rule: once less than this fraction of the initial stain is left (visible
            in the image), every setting stops wiping. Without it, J (which counts the fraction of the
            *current* stain removed) would keep rewarding full-force wipes of an almost clean table.

The oracle (which knows tau) uses the single-wipe 95 % depth d95(tau) measured by scripts/check_env.py
(d95 = 0.96, 1.23, 1.49, 1.77, 2.07, 2.35, 2.63 cm for tau = 4, 6, ..., 16 N). It is linear in tau:
d95 = ORACLE_SLOPE * tau + ORACLE_INTERCEPT, with residuals below 0.02 cm.
"""
TAU_RANGE = (4.0, 16.0)
F_MAX = 22.0
LAMBDA_FORCE = 0.05
DEPTH_RANGE = (0.0, 0.03)
CLEAN_THRESHOLD = 0.10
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
