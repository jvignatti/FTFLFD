"""Iteration 069: add strictly historical three-year AADT trajectory."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 69
runner.PARENT_ITERATION = 68
runner.SINGLE_CHANGE = "add lagged three-year AADT mean, range, and log change"
runner.AADT_SOURCE = "historical_2016"
runner.TEMPORAL_AADT = True
runner.AADT_PANEL_START_YEAR = 2006
runner.AADT_TREND_FEATURES.extend(
    ["aadt_log_change_3y", "aadt_log_mean_3y", "aadt_log_range_3y"]
)
runner.ALL_FEATURES.extend(runner.AADT_TREND_FEATURES)
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_069"


if __name__ == "__main__":
    runner.main()
