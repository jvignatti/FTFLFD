"""Iteration 083: add Census-terrain context to Poisson severity frequency."""

from pathlib import Path

from src.training import run_iter_082 as configured


runner = configured.runner
runner.ITERATION = 83
runner.PARENT_ITERATION = 82
runner.SINGLE_CHANGE = "binary overlapping windows -> stride-5 Poisson severity count"
runner.MODEL_KIND = "poisson_severity"
runner.POISSON_FATAL_WEIGHT = 25.0
runner.TRAIN_WINDOW_STRIDE = 5
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_083"


if __name__ == "__main__":
    runner.main()
