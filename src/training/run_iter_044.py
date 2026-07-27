"""Iteration 044: add leakage-safe 5x5 corridor history rates."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 44
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add leakage-safe 5x5 road-cell neighborhood history"
runner.NEIGHBOR_RADIUS = 2
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_044"
runner.ALL_FEATURES.extend(runner.NEIGHBOR_FEATURES)


if __name__ == "__main__":
    runner.main()
