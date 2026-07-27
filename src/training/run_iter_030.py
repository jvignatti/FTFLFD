"""Iteration 030: add the pre-validation VTrans high-crash inventory."""

from pathlib import Path

import pandas as pd

from src.training import run_iter_020 as runner


runner.ITERATION = 30
runner.PARENT_ITERATION = 24
runner.SINGLE_CHANGE = "add 2012-2016 VTrans high-crash-location inventory"
runner.TRAIN_ROW_START = pd.Timestamp("2017-01-01")
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_030"
runner.EXTRA_STATIC_FEATURES.extend(
    [
        "funcl_1_2_fraction",
        "funcl_3_4_fraction",
        "nhs_road_fraction",
        "speed_limit_known_fraction",
        "speed_limit_max",
    ]
)
runner.SPATIAL_FEATURES.extend(["grid_row", "grid_col"])
runner.HCL_FEATURES.extend(
    [
        "hcl_feature_count",
        "hcl_crashes_sum",
        "hcl_fatalities_sum",
        "hcl_severity_index_max",
        "is_2012_2016_hcl",
    ]
)
runner.ALL_FEATURES.extend(
    runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES + runner.HCL_FEATURES
)


if __name__ == "__main__":
    runner.main()
