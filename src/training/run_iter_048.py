"""Iteration 048: reduce tree capacity for stronger temporal generalization."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 48
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "regularize trees from 31/500 to 15 leaves/1000 minimum rows"
runner.NUM_LEAVES = 15
runner.MIN_CHILD_SAMPLES = 1_000
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_048"


if __name__ == "__main__":
    runner.main()
