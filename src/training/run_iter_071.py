"""Iteration 071: combine historical roads with lagged AADT trajectory."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 71
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "add lagged AADT trajectory to historical-road model"
runner.AADT_SOURCE = "historical_2016"
runner.TEMPORAL_AADT = True
runner.AADT_PANEL_START_YEAR = 2006
runner.ROAD_FEATURE_SOURCE = "historical_2018"
runner.AADT_TREND_FEATURES.extend(
    ["aadt_log_change_3y", "aadt_log_mean_3y", "aadt_log_range_3y"]
)
runner.ALL_FEATURES.extend(runner.AADT_TREND_FEATURES)
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_071"


if __name__ == "__main__":
    runner.main()
