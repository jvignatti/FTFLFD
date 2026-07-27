"""Iteration 043: moderately upweight fatal windows in the best physical model."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 43
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "fatal-positive loss multiplier 1 -> 2"
runner.FATAL_WEIGHT_MULTIPLIER = 2.0
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_043"


if __name__ == "__main__":
    runner.main()
