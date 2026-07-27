"""Iteration 060: leakage-safe dominant-corridor historical risk."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 60
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add expanding dominant town-route corridor severity rates"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_060"
runner.CORRIDOR_HISTORY = True
runner.ALL_FEATURES.extend(runner.CORRIDOR_FEATURES)


if __name__ == "__main__":
    runner.main()
