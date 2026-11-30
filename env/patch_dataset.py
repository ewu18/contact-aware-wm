"""Data collection for the spatial task: behaviour schedules, episode plans and the episode file format.

Schedules (what chooses the 18 depths of every wipe while collecting data):

  probe        (40 %)  wipe the stained patches, start depth and deepening step drawn per episode, a patch
                       is deepened while stain is left on it; half of the episodes remember the depths
                       from one spill to the next; small noise on every depth
  random       (30 %)  every wipe: a random subset of ALL patches at independent uniform depths (0-3 cm),
                       so the data also has clean patches wiped and stained patches skipped
  uniform      (15 %)  every wipe: one random depth on the stained patches (30 % of the episodes: on
                       every patch); shows the region boundaries most clearly
  near_oracle  (15 %)  an oracle's action (which knows the tau map) plus noise. Its depths give tau
                       away, so models that must not see tau through the action exclude these episodes
                       from training, as in the one-dimensional task.

The schedules see where the stain is (true amounts), which a behaviour policy may; only near_oracle
uses tau. Every wipe is also labelled with the two oracle actions for the state before it
(oracle_J, oracle_d95), which is what the policies are trained to imitate.

File format (one .npz per episode, T wipes):
  image_before, image_after   (T, H, W, 3) uint8      overhead images (no camera noise; added when read)
  action                      (T, P) float32          depth per patch (m), 0 = skipped
  oracle_J, oracle_d95        (T, P) float32          oracle actions for the state before the wipe
  stain_index                 (T,) int16              which spill of the episode
  removed_fraction, mean_force, max_avg_force (T,) float32;  n_strokes (T,) int16
  amount_before, amount_after (T, n, n) float16       stain amounts on the grid (privileged)
  tau_map                     (n, n) float32          hidden thresholds (privileged)
  patch_index                 (n, n) int8             patch that each grid cell belongs to (layout, not privileged)
  cleaned (N_STAINS,) float32, schedule, tau_seed, stain_seeds, n_lines, n_segments
"""

from pathlib import Path

import numpy as np

from env.patch_task import FixedDepth, PatchOracle, ProbeDeepen, owned_amount, MIN_PATCH_SHARE, run_patch_episode
from env.task import DEPTH_RANGE, N_STAINS

SCHEDULE_PROBS = {"probe": 0.40, "random": 0.30, "uniform": 0.15, "near_oracle": 0.15}
MIN_DEPTH = 0.0005   # m: the shallowest depth a schedule commands on a patch it wipes
NOISE_STD = 0.0015   # m


def _jitter(action: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaussian noise on the positive depths, kept inside the depth range (skipped patches stay skipped)."""
    noisy = np.clip(action + rng.normal(0.0, NOISE_STD, action.shape), MIN_DEPTH, DEPTH_RANGE[1])
    return np.where(action > 0, noisy, 0.0)


class CollectProbe:
    def __init__(self, env, rng: np.random.Generator):
        self.rng = rng
        self.inner = ProbeDeepen(env, start=rng.uniform(0.005, 0.020), step=rng.uniform(0.002, 0.008),
                                 memory=bool(rng.random() < 0.5))

    def __call__(self, ctx: dict) -> np.ndarray:
        return _jitter(self.inner(ctx), self.rng)


class CollectRandom:
    def __init__(self, env, rng: np.random.Generator):
        self.env, self.rng = env, rng

    def __call__(self, ctx: dict) -> np.ndarray:
        n = self.env.n_patches
        wiped = self.rng.random(n) < self.rng.uniform(0.3, 0.9)
        if not wiped.any():
            wiped[self.rng.integers(n)] = True
        return np.where(wiped, self.rng.uniform(MIN_DEPTH, DEPTH_RANGE[1], n), 0.0)


class CollectUniform:
    def __init__(self, env, rng: np.random.Generator):
        self.env, self.rng = env, rng
        self.everywhere = bool(rng.random() < 0.3)
        self.initial = 1.0

    def __call__(self, ctx: dict) -> np.ndarray:
        if ctx["wipe_in_stain"] == 0:
            self.initial = float(self.env.field.amount.sum())
        depth = self.rng.uniform(0.003, DEPTH_RANGE[1])
        if self.everywhere:
            return np.full(self.env.n_patches, depth)
        return np.where(owned_amount(self.env) >= MIN_PATCH_SHARE * self.initial, depth, 0.0)


class CollectNearOracle:
    def __init__(self, env, rng: np.random.Generator):
        self.rng = rng
        self.inner = PatchOracle(env, "J" if rng.random() < 0.5 else "d95")

    def __call__(self, ctx: dict) -> np.ndarray:
        return _jitter(self.inner(ctx), self.rng)


SCHEDULES = {"probe": CollectProbe, "random": CollectRandom, "uniform": CollectUniform,
             "near_oracle": CollectNearOracle}


def patch_episode_plan(index: int, base_seed: int) -> dict:
    """Everything random about episode `index`, from its own seed (independent of worker order)."""
    rng = np.random.default_rng([base_seed, index])
    names = list(SCHEDULE_PROBS)
    return {"tau_seed": int(rng.integers(2**31 - 1)),
            "stain_seeds": [int(x) for x in rng.integers(0, 2**31 - 1, N_STAINS)],
            "schedule": names[int(rng.choice(len(names), p=list(SCHEDULE_PROBS.values())))],
            "behaviour_seed": int(rng.integers(2**31 - 1))}


def collect_patch_episode(env, plan: dict, decide=None) -> dict:
    """Play one episode with the plan's schedule (or the given decider) and label every wipe with the
    oracle actions for the state before it."""
    if decide is None:
        decide = SCHEDULES[plan["schedule"]](env, np.random.default_rng(plan["behaviour_seed"]))
    oracle_j, oracle_95 = PatchOracle(env, "J"), PatchOracle(env, "d95")
    labels = []

    def choose(ctx: dict) -> np.ndarray:
        label = (oracle_j(ctx), oracle_95(ctx))     # before the behaviour acts, on the same state
        action = np.asarray(decide(ctx), dtype=float)
        if np.any(action > 0):                       # otherwise the spill ends without a wipe
            labels.append(label)
        return action

    episode = run_patch_episode(env, plan["tau_seed"], plan["stain_seeds"], choose)
    assert len(labels) == len(episode["records"])
    for record, (a_j, a_95) in zip(episode["records"], labels):
        record["oracle_J"], record["oracle_d95"] = a_j, a_95
    episode["n_lines"], episode["n_segments"] = env.n_lines, env.n_segments
    episode["patch_index"] = env.patch_index
    return episode


def save_patch_episode(path: str | Path, episode: dict, schedule: str = "") -> None:
    rec = episode["records"]
    n = episode["tau_map"].shape[0]
    patches = episode["n_lines"] * episode["n_segments"]

    def stack(key, dtype, shape):
        return np.array([r[key] for r in rec], dtype=dtype).reshape((len(rec),) + shape)

    image_shape = rec[0]["image_before"].shape if rec else (0, 0, 3)
    np.savez_compressed(
        path,
        image_before=stack("image_before", np.uint8, image_shape),
        image_after=stack("image_after", np.uint8, image_shape),
        action=stack("action", np.float32, (patches,)),
        oracle_J=stack("oracle_J", np.float32, (patches,)),
        oracle_d95=stack("oracle_d95", np.float32, (patches,)),
        stain_index=stack("stain_index", np.int16, ()),
        removed_fraction=stack("removed_fraction", np.float32, ()),
        mean_force=stack("mean_force", np.float32, ()),
        max_avg_force=stack("max_avg_force", np.float32, ()),
        n_strokes=stack("n_strokes", np.int16, ()),
        amount_before=stack("amount_before", np.float16, (n, n)),
        amount_after=stack("amount_after", np.float16, (n, n)),
        tau_map=episode["tau_map"].astype(np.float32),
        patch_index=episode["patch_index"].astype(np.int8),
        cleaned=np.array(episode["cleaned"], dtype=np.float32),
        schedule=np.array(schedule),
        tau_seed=np.int64(episode["tau_seed"]),
        stain_seeds=np.array(episode["stain_seeds"], dtype=np.int64),
        n_lines=np.int16(episode["n_lines"]),
        n_segments=np.int16(episode["n_segments"]),
    )


def load_patch_episode(path: str | Path) -> dict:
    with np.load(path) as f:
        ep = {k: f[k] for k in f.files}
    ep["schedule"] = str(ep["schedule"])
    return ep
