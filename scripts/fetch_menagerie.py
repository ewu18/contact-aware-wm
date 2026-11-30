"""Fetch MuJoCo Menagerie (Franka Panda model) at the pinned commit into ./mujoco_menagerie.

    uv run python scripts/fetch_menagerie.py           # fetch, or check an existing copy
    uv run python scripts/fetch_menagerie.py --force   # move an existing copy to the pinned commit

Only one commit is downloaded (shallow fetch by hash), not the whole history.
"""

import argparse
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "79a68d43c43bf2a2b281495be4c0fe7759506db2"  # used for all reported results


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="mujoco_menagerie")
    parser.add_argument("--force", action="store_true", help="check out the pinned commit in an existing copy")
    args = parser.parse_args()
    target = Path(args.dir)

    if (target / ".git").exists():
        head = git("rev-parse", "HEAD", cwd=target)
        if head == COMMIT:
            print(f"{target} is at the pinned commit {COMMIT[:7]}")
            return
        if not args.force:
            sys.exit(f"{target} is at {head[:7]}, not the pinned commit {COMMIT[:7]}; rerun with --force to switch")
    else:
        target.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=target)
        git("remote", "add", "origin", URL, cwd=target)

    print(f"Fetching {URL} at {COMMIT[:7]} ...")
    git("fetch", "-q", "--depth", "1", "origin", COMMIT, cwd=target)
    git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=target)
    print(f"{target} is at the pinned commit {COMMIT[:7]}")


if __name__ == "__main__":
    main()
