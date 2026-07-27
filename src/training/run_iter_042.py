"""Iteration 042: add fine seasonal-cycle and travel-holiday exposure."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 42
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add deterministic seasonal-cycle and travel-holiday features"
runner.EXTENDED_CALENDAR = True
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_042"
runner.ALL_FEATURES.extend(runner.EXTENDED_CALENDAR_FEATURES)


if __name__ == "__main__":
    runner.main()
