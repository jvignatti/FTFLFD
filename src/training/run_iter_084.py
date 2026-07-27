"""Iteration 084: reduce enriched Poisson fatal count weight to 10."""

from pathlib import Path

from src.training import run_iter_083 as configured


runner = configured.runner
runner.ITERATION = 84
runner.PARENT_ITERATION = 83
runner.SINGLE_CHANGE = "Poisson fatal count weight 25 -> 10"
runner.POISSON_FATAL_WEIGHT = 10.0
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_084"


if __name__ == "__main__":
    runner.main()
