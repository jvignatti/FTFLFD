"""Iteration 078: independent fatal-vs-injury conditional severity score."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 78
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "combined-injury target -> conditional fatal-vs-injury target"
runner.MODEL_KIND = "conditional_fatal"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_078"


if __name__ == "__main__":
    runner.main()
