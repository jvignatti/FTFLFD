"""Iteration 070: replace current road attributes with March 2018 centerline."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 70
runner.PARENT_ITERATION = 68
runner.SINGLE_CHANGE = "current road features -> March 2018 archived centerline"
runner.AADT_SOURCE = "historical_2016"
runner.TEMPORAL_AADT = True
runner.ROAD_FEATURE_SOURCE = "historical_2018"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_070"


if __name__ == "__main__":
    runner.main()
