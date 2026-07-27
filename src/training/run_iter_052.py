"""Iteration 052: use a conservative ordinal fatal severity bonus."""

from pathlib import Path

from src.training import run_iter_051 as configured


runner = configured.runner
runner.ITERATION = 52
runner.PARENT_ITERATION = 51
runner.SINGLE_CHANGE = "ordinal fatal score 5 -> 2"
runner.SEVERITY_TARGET_BONUS = 1.0
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_052"


if __name__ == "__main__":
    runner.main()
