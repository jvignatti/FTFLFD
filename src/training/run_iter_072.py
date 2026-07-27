"""Iteration 072: HSM-style non-overlapping Poisson severity frequency."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 72
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "binary overlapping windows -> stride-5 Poisson severity count"
runner.MODEL_KIND = "poisson_severity"
runner.POISSON_FATAL_WEIGHT = 25.0
runner.TRAIN_WINDOW_STRIDE = 5
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_072"


if __name__ == "__main__":
    runner.main()
