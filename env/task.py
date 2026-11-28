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
"""
TAU_RANGE = (4.0, 16.0)
F_MAX = 22.0
LAMBDA_FORCE = 0.05
DEPTH_RANGE = (0.0, 0.03)


def planning_objective(removed_fraction: float, mean_force: float) -> float:
    """J = removal - lambda * force, for one wipe."""
    return removed_fraction - LAMBDA_FORCE * mean_force


def is_unsafe(max_avg_force: float) -> bool:
    return max_avg_force > F_MAX
