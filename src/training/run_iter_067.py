"""Iteration 067: replace future 2024 AADT with official 2016 exposure."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 67
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "replace post-validation 2024 AADT with official 2016 AADT"
runner.AADT_SOURCE = "historical_2016"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_067"


if __name__ == "__main__":
    runner.main()
