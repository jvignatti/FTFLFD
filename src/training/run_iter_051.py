"""Iteration 051: learn an ordinal FSI/fatal severity ranking target."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 51
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "binary FSI objective -> weighted ordinal severity regression"
runner.MODEL_KIND = "severity_regression"
runner.SEVERITY_TARGET_BONUS = 4.0
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_051"


if __name__ == "__main__":
    runner.main()
