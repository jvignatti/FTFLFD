"""Iteration 068: lagged year-specific historical AADT exposure."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 68
runner.PARENT_ITERATION = 67
runner.SINGLE_CHANGE = "static 2016 AADT -> one-year-lagged 2009-2016 AADT panel"
runner.AADT_SOURCE = "historical_2016"
runner.TEMPORAL_AADT = True
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_068"


if __name__ == "__main__":
    runner.main()
