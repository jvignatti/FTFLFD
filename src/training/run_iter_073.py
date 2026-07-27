"""Iteration 073: fatal-only non-overlapping Poisson frequency."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 73
runner.PARENT_ITERATION = 72
runner.SINGLE_CHANGE = "weighted severe count -> fatal-only Poisson target"
runner.MODEL_KIND = "poisson_severity"
runner.POISSON_TARGET_KIND = "fatal"
runner.TRAIN_WINDOW_STRIDE = 5
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_073"


if __name__ == "__main__":
    runner.main()
