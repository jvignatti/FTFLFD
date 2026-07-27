"""Iteration 049: reduce boosting rounds while retaining tree capacity."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 49
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "reduce boosting rounds from 300 to 100"
runner.N_ESTIMATORS = 100
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_049"


if __name__ == "__main__":
    runner.main()
