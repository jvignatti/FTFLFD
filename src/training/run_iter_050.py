"""Iteration 050: moderate the positive class weight in the physical model."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 50
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "balanced positive weight (~88x) -> fixed 40x"
runner.POSITIVE_CLASS_WEIGHT = 40.0
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_050"


if __name__ == "__main__":
    runner.main()
