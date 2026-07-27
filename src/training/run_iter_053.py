"""Iteration 053: benchmark XGBoost on the strongest physical feature set."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 53
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "LightGBM -> XGBoost histogram boosting"
runner.MODEL_KIND = "xgboost"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_053"


if __name__ == "__main__":
    runner.main()
