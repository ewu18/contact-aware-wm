"""Set a test-time objective (F_MAX, LAMBDA_FORCE) before env.task is imported.

env/task.py reads CAW_F_MAX and CAW_LAMBDA_FORCE once, at import. Scripts call one of these functions at
the very top, before importing anything from env/ or learning/:
  from_argv()     evaluate.py: take --f-max / --lambda-force from the command line
  from_results()  analysis scripts: take the objective that evaluate.py saved next to its results
                  (objective.json in the folder of --results), so the analysis uses the same values
"""
import json
import os
import sys
from pathlib import Path

FLAGS = {"--f-max": "CAW_F_MAX", "--lambda-force": "CAW_LAMBDA_FORCE"}
KEYS = {"f_max": "CAW_F_MAX", "lambda_force": "CAW_LAMBDA_FORCE"}


def from_argv() -> None:
    for flag, var in FLAGS.items():
        if flag in sys.argv:
            os.environ[var] = sys.argv[sys.argv.index(flag) + 1]


def from_results(default: str = "runs/eval/results.json") -> None:
    path = Path(sys.argv[sys.argv.index("--results") + 1]) if "--results" in sys.argv else Path(default)
    saved = path.parent / "objective.json"
    if saved.exists():
        for key, value in json.loads(saved.read_text()).items():
            if key in KEYS:
                os.environ[KEYS[key]] = str(value)
