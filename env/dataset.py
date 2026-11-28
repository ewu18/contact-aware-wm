"""Episodes, their storage, and the data-collection depth schedules.

An episode is one table (hidden tau) with N_STAINS stains that appear one after another. Each stain is
wiped until less than CLEAN_THRESHOLD of it is left or MAX_WIPES_PER_STAIN wipes were used; then the
next stain appears. One episode is stored as one compressed .npz file with one entry per wipe
(W wipes in total, W <= N_STAINS * MAX_WIPES_PER_STAIN):

    image_before      (W, H, W_img, 3) uint8   overhead image right before the wipe
    image_after       (W, H, W_img, 3) uint8   overhead image right after the wipe
    depth             (W,) float32             commanded depth (m)
    stain_index       (W,) int16               which stain (0, 1, 2, ...) the wipe was on
    removed_fraction  (W,) float32             fraction of the stain present before the wipe that it removed
    amount_before     (W, n, n) float16        stain grid before the wipe, privileged
    amount_after      (W, n, n) float16        stain grid after the wipe, privileged
    mean_force        (W,) float32             pass-averaged force on the stain (N), privileged
    max_avg_force     (W,) float32             max 0.5 s moving-average force (N), privileged (safety)
    tau               () float32               hidden cleaning threshold (N), privileged
    cleaned           (N_STAINS,) float32      cleaned fraction of each stain at the end
    schedule          () str                   depth schedule used to collect the episode
    stain_seeds       (N_STAINS,) int64        seeds of the random stains
"""
from pathlib import Path
from typing import Callable

import numpy as np

from env.task import CLEAN_THRESHOLD, DEPTH_RANGE, MAX_WIPES_PER_STAIN, N_STAINS, oracle_depth

# Mixture of depth schedules used for data collection (probabilities sum to 1).
SCHEDULE_PROBS = {"increasing": 0.5, "random": 0.3, "near_oracle": 0.2}


def sample_depths(schedule: str, tau: float, n_wipes: int, rng: np.random.Generator) -> np.ndarray:
    """Commanded depths (m) for up to n_wipes wipes, consumed in order across the stains.

    increasing   start shallow (0.25-1.5 cm) and deepen by 0.2-0.8 cm each wipe: "probe, then press harder"
    random       independent uniform depths over the whole action range, including unsafe ones
    near_oracle  the oracle's single-wipe 95 % depth for this tau, plus Gaussian noise (0.15 cm)
    """
    lo, hi = DEPTH_RANGE
    if schedule == "increasing":
        d = rng.uniform(0.0025, 0.015) + np.concatenate([[0.0], np.cumsum(rng.uniform(0.002, 0.008, n_wipes - 1))])
    elif schedule == "random":
        d = rng.uniform(lo, hi, n_wipes)
    elif schedule == "near_oracle":
        d = oracle_depth(tau) + rng.normal(0.0, 0.0015, n_wipes)
    else:
        raise ValueError(f"unknown schedule: {schedule}")
    return np.clip(d, lo, hi)


def run_episode(env, tau: float, stain_seeds, choose_depth: Callable[[dict], float]) -> dict:
    """Play one episode in a WipeEnv.

    choose_depth(context) returns the depth for the next wipe; context holds the current image, the
    history so far (list of per-wipe records), the stain index, and the wipe index within the stain.
    A returned depth of 0 means "stop wiping this stain". Returns the episode as a dict of lists.
    """
    records = []
    cleaned = []
    for k, seed in enumerate(stain_seeds):
        image = env.reset(tau=tau, stain_seed=seed) if k == 0 else env.new_stain(stain_seed=seed)
        initial = env.field.amount.sum()
        for j in range(MAX_WIPES_PER_STAIN):
            if env.field.amount.sum() < CLEAN_THRESHOLD * initial:
                break
            d = float(choose_depth({"image": image, "history": records, "stain_index": k, "wipe_in_stain": j}))
            if d <= 0:
                break
            image_after, info = env.step(d)
            records.append({"image_before": image, "image_after": image_after, "depth": d, "stain_index": k,
                            "removed_fraction": info["removed_fraction"], "amount_before": info["amount_before"],
                            "amount_after": info["amount_after"], "mean_force": info["mean_force"],
                            "max_avg_force": info["max_avg_force"]})
            image = image_after
        cleaned.append(1.0 - env.field.amount.sum() / initial)
    return {"records": records, "cleaned": cleaned, "tau": float(tau), "stain_seeds": list(stain_seeds)}


def save_episode(path: str | Path, episode: dict, schedule: str = "") -> None:
    rec = episode["records"]
    stack = lambda key, dtype: np.array([r[key] for r in rec], dtype=dtype)
    np.savez_compressed(
        path,
        image_before=stack("image_before", np.uint8),
        image_after=stack("image_after", np.uint8),
        depth=stack("depth", np.float32),
        stain_index=stack("stain_index", np.int16),
        removed_fraction=stack("removed_fraction", np.float32),
        amount_before=stack("amount_before", np.float16),
        amount_after=stack("amount_after", np.float16),
        mean_force=stack("mean_force", np.float32),
        max_avg_force=stack("max_avg_force", np.float32),
        tau=np.float32(episode["tau"]),
        cleaned=np.array(episode["cleaned"], dtype=np.float32),
        schedule=np.array(schedule),
        stain_seeds=np.array(episode["stain_seeds"], dtype=np.int64),
    )


def load_episode(path: str | Path) -> dict:
    with np.load(path) as f:
        ep = {k: f[k] for k in f.files}
    ep["schedule"] = str(ep.get("schedule", ""))
    return ep


def episode_seeds(index: int, base_seed: int) -> dict:
    """Everything random about episode `index`, from its own seed (independent of worker order)."""
    rng = np.random.default_rng([base_seed, index])
    from env.task import TAU_RANGE
    tau = float(rng.uniform(*TAU_RANGE))
    schedule = str(rng.choice(list(SCHEDULE_PROBS), p=list(SCHEDULE_PROBS.values())))
    depths = sample_depths(schedule, tau, N_STAINS * MAX_WIPES_PER_STAIN, rng)
    stain_seeds = [int(x) for x in rng.integers(0, 2**31 - 1, N_STAINS)]
    return {"tau": tau, "schedule": schedule, "depths": depths.tolist(), "stain_seeds": stain_seeds}
