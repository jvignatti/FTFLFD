"""Iteration 076: add strictly-prior fatal-risk crash-context profiles."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 76
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "add strictly-prior crash-context fractions"
runner.CRASH_PROFILE_HISTORY = True
runner.ALL_FEATURES.extend(runner.CRASH_PROFILE_COLUMNS)
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_076"


if __name__ == "__main__":
    runner.main()
