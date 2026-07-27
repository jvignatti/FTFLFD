"""Iteration 040: fit the best physical model on recent pre-validation windows."""

from pathlib import Path

import pandas as pd

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 40
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "learner fit window 2010-2019 -> 2015-2019"
runner.TRAIN_ROW_START = pd.Timestamp("2015-01-01")
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_040"


if __name__ == "__main__":
    runner.main()
