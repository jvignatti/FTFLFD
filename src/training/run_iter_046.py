"""Iteration 046: add strictly as-of recent histories to the physical model."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 46
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add strictly prior 30/90/365-day nonfatal crash histories"
runner.ROLLING_HISTORY = True
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_046"
runner.ALL_FEATURES.extend(runner.ROLLING_FEATURES)


if __name__ == "__main__":
    runner.main()
