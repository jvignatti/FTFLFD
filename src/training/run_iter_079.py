"""Iteration 079: moderately increase eligible LightGBM interaction capacity."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 79
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "31 leaves/500 minimum rows -> 63 leaves/250 minimum rows"
runner.NUM_LEAVES = 63
runner.MIN_CHILD_SAMPLES = 250
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_079"


if __name__ == "__main__":
    runner.main()
