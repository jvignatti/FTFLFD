"""Iteration 029: add pre-validation ARAN grade, crossfall, and lane width."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 29
runner.PARENT_ITERATION = 24
runner.SINGLE_CHANGE = "add official 2015 ARAN roadway measurement bundle"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_029"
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
runner.ARAN_FEATURES.extend(
    [
        "aran_abs_grade_mean",
        "aran_abs_grade_max",
        "aran_abs_xfall_mean",
        "aran_lane_width_mean",
        "aran_point_count",
        "has_aran_measurement",
    ]
)
runner.ALL_FEATURES.extend(
    runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES + runner.ARAN_FEATURES
)


if __name__ == "__main__":
    runner.main()
