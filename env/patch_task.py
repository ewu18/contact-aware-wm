"""Episodes, score and reference deciders of the spatial task (env/patch_env.py). No learning here.

Episode: one table (one hidden tau map) and N_STAINS spills in a row; each spill is wiped until less
than CLEAN_THRESHOLD of it is left, the decider returns an all-zero action, or MAX_WIPES_PER_SPILL
wipes were used. Score = sum of cleaned fractions - LAMBDA_FORCE * total force, where the force of a
wipe is the sum of its strokes' sliding forces divided by the number of patches.

Reference deciders (privileged information in brackets):

  PatchOracle("J")     [tau map, stain]  per patch, the depth that maximizes removed stain - lambda * force
  PatchOracle("d95")   [tau map, stain]  per patch, the smallest depth that removes 95 % of the patch's stain
  ProbeDeepen          [stain]           starts every stained patch at a fixed depth and deepens a patch
                                         by a fixed step each time stain is left on it; with memory=True
                                         a patch starts later spills at the depth it ended the last one
  FixedDepth           [stain] or none   one depth on the stained patches, or on every patch (blind)

"Stain" means the true stain amounts, i.e. perfect perception of where the stain is; none of the
references except the oracles knows anything about tau. Oracles treat patches independently (a
stroke also wipes a margin of its neighbours' cells, which they ignore), so they are strong
references, not exact optima.
"""

from typing import Callable

import numpy as np

from env.task import CLEAN_THRESHOLD, DEPTH_RANGE, LAMBDA_FORCE, N_STAINS, episode_score, predicted_unsafe

MAX_WIPES_PER_SPILL = 4
DEPTH_GRID = np.round(np.arange(DEPTH_RANGE[0], DEPTH_RANGE[1] + 1e-9, 0.0005), 6)   # 61 depths, 0.05 cm apart
MIN_PATCH_SHARE = 0.005     # references ignore a patch holding less than this share of the spill


TEST_SEED = 20261130        # test tables never overlap the training tables (those use seed 0)


def test_tables(n: int, seed: int = TEST_SEED) -> list[tuple[int, list[int]]]:
    """The first n test tables: (tau_seed, [stain seeds]). Every evaluation plays the same tables."""
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(2**31 - 1)), [int(x) for x in rng.integers(0, 2**31 - 1, N_STAINS)]) for _ in range(n)]


def safe_depths() -> np.ndarray:
    """Positive grid depths whose calibrated peak force stays within the current safety limit."""
    return DEPTH_GRID[(DEPTH_GRID > 0) & ~predicted_unsafe(DEPTH_GRID)]


def run_patch_episode(env, tau_seed: int | None, stain_seeds, choose_action: Callable[[dict], np.ndarray],
                      tau_map: np.ndarray | None = None, max_wipes: int = MAX_WIPES_PER_SPILL) -> dict:
    """Play one episode in a PatchWipeEnv.

    choose_action(context) returns the depths (m) for the next wipe, one per patch; context holds the
    current image, the history so far (list of per-wipe records), the spill index and the wipe index
    within the spill. An action without a positive depth means "stop wiping this spill".
    """
    records, cleaned = [], []
    for k, seed in enumerate(stain_seeds):
        if k == 0:
            image = env.reset(tau_map=tau_map, tau_seed=tau_seed, stain_seed=seed)
        else:
            image = env.new_stain(stain_seed=seed)
        initial = env.field.amount.sum()
        for j in range(max_wipes):
            if env.field.amount.sum() < CLEAN_THRESHOLD * initial:
                break
            action = np.asarray(choose_action({"image": image, "history": records, "stain_index": k,
                                               "wipe_in_stain": j}), dtype=float).reshape(env.n_patches)
            if not np.any(action > 0):
                break
            image_after, info = env.step(action)
            records.append({"image_before": image, "image_after": image_after, "action": action.copy(),
                            "stain_index": k, "removed_fraction": info["removed_fraction"],
                            "amount_before": info["amount_before"], "amount_after": info["amount_after"],
                            "mean_force": info["mean_force"], "max_avg_force": info["max_avg_force"],
                            "n_strokes": info["n_strokes"]})
            image = image_after
        cleaned.append(1.0 - env.field.amount.sum() / initial)
    return {"records": records, "cleaned": cleaned, "tau_map": env.tau_map.copy(),
            "tau_seed": tau_seed, "stain_seeds": list(stain_seeds)}


def patch_episode_score(episode: dict) -> float:
    return episode_score(episode["cleaned"], sum(r["mean_force"] for r in episode["records"]))


def owned_amount(env) -> np.ndarray:
    """Stain amount in the cells of each patch (privileged)."""
    return np.bincount(env.patch_index.ravel(), weights=env.field.amount.ravel(), minlength=env.n_patches)


class _SpillTracker:
    """Remembers the stain total at the start of the current spill (shares are relative to it)."""

    def __init__(self, env):
        self.env, self.initial = env, 1.0

    def start(self, ctx: dict) -> None:
        if ctx["wipe_in_stain"] == 0:
            self.initial = float(self.env.field.amount.sum())


class PatchOracle(_SpillTracker):
    """Knows the tau map and the stain. mode "J": per patch, the grid depth that maximizes the removed
    share of the spill minus lambda * stroke force / n_patches (0 = skip if nothing pays). mode "d95":
    per patch holding at least MIN_PATCH_SHARE of the spill, the smallest safe depth that removes 95 %
    of the patch's stain (the deepest safe depth if none does)."""

    def __init__(self, env, mode: str = "J"):
        super().__init__(env)
        assert mode in ("J", "d95")
        self.mode = mode

    def __call__(self, ctx: dict) -> np.ndarray:
        self.start(ctx)
        env, depths = self.env, safe_depths()
        own = owned_amount(env)
        action = np.zeros(env.n_patches)
        for p in np.flatnonzero(own > 0):
            if self.mode == "d95" and own[p] < MIN_PATCH_SHARE * self.initial:
                continue
            crop = env.crops[p]
            mine = env.patch_index[crop] == p
            amount, tau = env.field.amount[crop][mine], env.tau_map[crop]
            removed, force = np.zeros(len(depths)), np.zeros(len(depths))
            for i, d in enumerate(depths):
                phys = env._stroke_physics(int(p), float(d))
                removed[i] = float((amount * env.stroke_removal(phys, tau)[mine]).sum())
                force[i] = phys["slide_force"]
            if self.mode == "J":
                gain = removed / self.initial - LAMBDA_FORCE * force / env.n_patches
                best = int(np.argmax(gain))
                action[p] = depths[best] if gain[best] > 0 else 0.0
            else:
                enough = np.flatnonzero(removed >= 0.95 * own[p])
                action[p] = depths[enough[0]] if len(enough) else depths[-1]
        return action


class ProbeDeepen(_SpillTracker):
    """Knows where the stain is, nothing about tau: wipes every patch holding at least MIN_PATCH_SHARE of
    the spill, at `start` the first time and `step` deeper each time stain is left on it. With memory,
    a patch starts later spills at the depth it ended the previous one on."""

    def __init__(self, env, start: float = 0.015, step: float = 0.005, memory: bool = False):
        super().__init__(env)
        self.start_depth, self.step, self.memory = start, step, memory
        self.depth = np.zeros(env.n_patches)       # last depth used on each patch (0 = not yet wiped)
        self.table_started = False

    def __call__(self, ctx: dict) -> np.ndarray:
        self.start(ctx)
        if ctx["wipe_in_stain"] == 0:
            if ctx["stain_index"] == 0:
                self.depth[:], self.remembered = 0.0, np.zeros(self.env.n_patches)
            else:
                self.remembered = self.depth.copy() if self.memory else np.zeros(self.env.n_patches)
                self.depth[:] = 0.0
        d_max = safe_depths()[-1]
        stained = owned_amount(self.env) >= MIN_PATCH_SHARE * self.initial
        action = np.zeros(self.env.n_patches)
        for p in np.flatnonzero(stained):
            if self.depth[p] > 0:
                self.depth[p] = min(self.depth[p] + self.step, d_max)
            else:
                self.depth[p] = min(self.remembered[p] if self.remembered[p] > 0 else self.start_depth, d_max)
            action[p] = self.depth[p]
        return action


class FixedDepth(_SpillTracker):
    """One depth (default: the deepest safe one) on the stained patches, or on every patch (blind)."""

    def __init__(self, env, depth: float | None = None, stained_only: bool = True):
        super().__init__(env)
        self.fixed, self.stained_only = depth, stained_only

    def __call__(self, ctx: dict) -> np.ndarray:
        self.start(ctx)
        d = min(self.fixed, safe_depths()[-1]) if self.fixed is not None else safe_depths()[-1]
        if not self.stained_only:
            return np.full(self.env.n_patches, d)
        return np.where(owned_amount(self.env) >= MIN_PATCH_SHARE * self.initial, d, 0.0)
