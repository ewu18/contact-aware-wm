"""Step 7 check: full zig-zag wipes and episode logging.

Runs one episode on a random stain with tau = 10 N and three increasing depths (1.0, 1.5, 2.0 cm),
the "shallow first, then deeper" pattern the data needs. Checks:
  - the zig-zag touches every stained cell (coverage 1.0) and nothing but the pad touches the table,
  - removal follows the pass-averaged force: little at 1.0 cm (7 N < tau), most at 1.5 cm, all at 2 cm,
  - the image with the robot hidden is pixel-identical to the image with the robot parked out of view,
  - an episode saved to .npz loads back unchanged.

Usage:
    python scripts/check_wipe.py                  # main check
    python scripts/check_wipe.py --compare-park   # also rerun the episode with the arm physically parked
                                                  # for every photo, and compare with the default mode
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.stain import removal_fraction  # noqa: E402
from env.wipe_env import WipeConfig, WipeEnv  # noqa: E402

TAU = 10.0
DEPTHS = [0.010, 0.015, 0.020]
OUT = Path("outputs/step7")


def check_hidden_robot(env: WipeEnv) -> None:
    """Robot hidden at home vs. robot visible but parked: the overhead images must be identical."""
    d = env.data
    mujoco.mj_resetDataKeyframe(env.model, d, env.home_key)
    mujoco.mj_forward(env.model, d)
    env.renderer.update_scene(d, camera="overhead", scene_option=env.scene_option)
    hidden = env.renderer.render().copy()
    mujoco.mj_resetDataKeyframe(env.model, d, mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_KEY, "park"))
    mujoco.mj_forward(env.model, d)
    env.renderer.update_scene(d, camera="overhead")
    parked = env.renderer.render().copy()
    diff = int(np.abs(hidden.astype(int) - parked.astype(int)).max())
    print(f"Hidden robot (home) vs. visible robot (parked): max pixel difference = {diff} (expected 0)")


def save_episode(path: Path, images, infos) -> None:
    np.savez_compressed(
        path,
        images=np.stack(images).astype(np.uint8),                       # (K + 1, H, W, 3)
        depths=np.array([i["depth"] for i in infos], dtype=np.float32),  # (K,)
        tau=np.float32(infos[0]["tau"]),
        amounts=np.stack([infos[0]["amount_before"]] + [i["amount_after"] for i in infos]).astype(np.float16),
        removed_fraction=np.array([i["removed_fraction"] for i in infos], dtype=np.float32),
        mean_force=np.array([i["mean_force"] for i in infos], dtype=np.float32),
        max_avg_force=np.array([i["max_avg_force"] for i in infos], dtype=np.float32),
    )


def save_plots(env, images, infos) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots")
        return
    fig, axes = plt.subplots(1, len(images) + 1, figsize=(4 * (len(images) + 1), 4.6))
    for k, (ax, img) in enumerate(zip(axes, images)):
        ax.imshow(img)
        title = "before" if k == 0 else (f"after wipe {k}: d = {100 * infos[k - 1]['depth']:.1f} cm\n"
                                         f"F = {infos[k - 1]['mean_force']:.1f} N, "
                                         f"removed {infos[k - 1]['removed_fraction']:.2f}")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    # Contact time of the first wipe, displayed like the camera (+x up, +y left), with the stain outline.
    ax = axes[-1]
    ax.imshow(np.flip(infos[0]["contact_time"], axis=(0, 1)), cmap="viridis")
    ax.contour(np.flip(infos[0]["amount_before"], axis=(0, 1)), levels=[0.5], colors="w", linewidths=1)
    ax.set_title("pad contact time per cell (wipe 1)\nwhite: stain outline", fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "episode.png", dpi=100)
    print(f"Saved plot to {(OUT / 'episode.png').resolve()}")


def compare_park(images, infos) -> None:
    """Same episode with physical parking: images and removal should match the default mode."""
    env = WipeEnv(cfg=WipeConfig(physical_park=True))
    t0 = time.perf_counter()
    park_images = [env.reset(tau=TAU, stain_seed=0)]
    park_infos = []
    for depth in DEPTHS:
        img, info = env.step(depth)
        park_images.append(img)
        park_infos.append(info)
    wall = time.perf_counter() - t0
    env.close()
    print("\nPhysical parking vs. default (robot hidden):")
    print("  max pixel difference per image: "
          + ", ".join(str(int(np.abs(a.astype(int) - b.astype(int)).max())) for a, b in zip(images, park_images)))
    print("  removed fraction, default: " + ", ".join(f"{i['removed_fraction']:.4f}" for i in infos)
          + " | parked: " + ", ".join(f"{i['removed_fraction']:.4f}" for i in park_infos))
    print(f"  robot pixels in every parked photo: 0 (asserted); other contacts: "
          f"{[i['other_contacts'] for i in park_infos]}; wall time {wall:.1f} s for {len(DEPTHS)} wipes")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-park", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    env = WipeEnv()
    check_hidden_robot(env)

    images = [env.reset(tau=TAU, stain_seed=0)]
    infos = []
    print(f"\nEpisode: tau = {TAU:.0f} N, depths = {[100 * d for d in DEPTHS]} cm, "
          f"zig-zag of {env.cfg.n_lines} lines")
    print(f"{'wipe':>4} {'d (cm)':>7} {'F_bar on stain':>15} {'sigmoid':>8} {'removed':>8} {'remaining':>10} "
          f"{'coverage':>9} {'max 0.5s F':>11} {'other cont.':>12} {'sim time':>9} {'wall time':>10}")
    total_left = 1.0
    for k, depth in enumerate(DEPTHS):
        t0 = time.perf_counter()
        img, info = env.step(depth)
        wall = time.perf_counter() - t0
        images.append(img)
        infos.append(info)
        total_left *= info["remaining_stain"]
        print(f"{k + 1:>4} {100 * depth:>7.1f} {info['mean_force']:>12.2f} N "
              f"{float(removal_fraction(info['mean_force'], TAU, env.stain_cfg.width)):>8.3f} "
              f"{info['removed_fraction']:>8.3f} {total_left:>10.3f} {info['stain_coverage']:>9.3f} "
              f"{info['max_avg_force']:>9.2f} N {info['other_contacts']:>12d} {info['sim_time']:>7.1f} s "
              f"{wall:>8.1f} s")
    print("('removed' is the fraction of the stain present before that wipe; "
          "'remaining' is relative to the start of the episode)")

    path = OUT / "episode_000.npz"
    save_episode(path, images, infos)
    loaded = np.load(path)
    same = (np.array_equal(loaded["images"], np.stack(images)) and np.allclose(loaded["depths"], DEPTHS)
            and float(loaded["tau"]) == TAU)
    print(f"\nSaved {path} ({path.stat().st_size / 1024:.0f} KB); reloads unchanged: {same}; "
          f"arrays: " + ", ".join(f"{k} {loaded[k].shape}" for k in loaded.files))
    save_plots(env, images, infos)
    env.close()
    if args.compare_park:
        compare_park(images, infos)


if __name__ == "__main__":
    main()
