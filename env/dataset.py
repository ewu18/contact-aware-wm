"""Episode storage and the data-collection depth schedules.

An episode is one table (hidden tau, one random stain) wiped K times. It is stored as one compressed
.npz file:

    images            (K + 1, H, W, 3) uint8   overhead image before the first wipe and after each wipe
    depths            (K,) float32             commanded depth of each wipe (m)
    tau               () float32               hidden cleaning threshold (N), privileged
    amounts           (K + 1, n, n) float16    stain grid before the first wipe and after each wipe, privileged
    removed_fraction  (K,) float32             fraction of the stain present before each wipe that it removed
    mean_force        (K,) float32             pass-averaged force on the stain (N), privileged
    max_avg_force     (K,) float32             max 0.5 s moving-average force (N), privileged (safety)
    schedule          () str                   which depth schedule generated the episode
    stain_seed        () int64                 seed of the random stain
"""
from pathlib import Path

import numpy as np

from env.task import DEPTH_RANGE, oracle_depth

# Mixture of depth schedules used for data collection (probabilities sum to 1).
SCHEDULE_PROBS = {"increasing": 0.5, "random": 0.3, "near_oracle": 0.2}


def sample_depths(schedule: str, tau: float, n_wipes: int, rng: np.random.Generator) -> np.ndarray:
    """Commanded depths (m) for one episode.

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


def save_episode(path: str | Path, images, infos, schedule: str = "", stain_seed: int = -1) -> None:
    np.savez_compressed(
        path,
        images=np.stack(images).astype(np.uint8),
        depths=np.array([i["depth"] for i in infos], dtype=np.float32),
        tau=np.float32(infos[0]["tau"]),
        amounts=np.stack([infos[0]["amount_before"]] + [i["amount_after"] for i in infos]).astype(np.float16),
        removed_fraction=np.array([i["removed_fraction"] for i in infos], dtype=np.float32),
        mean_force=np.array([i["mean_force"] for i in infos], dtype=np.float32),
        max_avg_force=np.array([i["max_avg_force"] for i in infos], dtype=np.float32),
        schedule=np.array(schedule),
        stain_seed=np.int64(stain_seed),
    )


def load_episode(path: str | Path) -> dict:
    with np.load(path) as f:
        ep = {k: f[k] for k in f.files}
    ep["schedule"] = str(ep.get("schedule", ""))
    return ep
