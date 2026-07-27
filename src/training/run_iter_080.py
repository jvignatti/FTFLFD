"""Iteration 080: use gradient-based one-side sampling for hard examples."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 80
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "GBDT bagging strategy -> gradient-based one-side sampling"
runner.BOOSTING_TYPE = "goss"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_080"


if __name__ == "__main__":
    runner.main()
