"""Iteration 033: add explicitly pre-2020 roadway-width design records."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 33
runner.PARENT_ITERATION = 31
runner.SINGLE_CHANGE = "add pre-2020 VTrans lane, median, and shoulder bundle"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_033"
runner.EXTRA_STATIC_FEATURES.extend(
    [
        "funcl_1_2_fraction",
        "funcl_3_4_fraction",
        "nhs_road_fraction",
        "speed_limit_known_fraction",
        "speed_limit_max",
        "road_sinuosity_max",
        "turn_radians_per_km_mean",
        "turn_radians_per_km_max",
    ]
)
runner.SPATIAL_FEATURES.extend(["grid_row", "grid_col"])
runner.ROAD_WIDTH_FEATURES.extend(
    [
        "width_through_lanes_max",
        "width_total_lanes_max",
        "width_median_mean",
        "width_shoulder_right_mean",
        "width_shoulder_left_mean",
        "width_divided_fraction",
        "width_record_count",
        "has_precutoff_width",
    ]
)
runner.ALL_FEATURES.extend(
    runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES + runner.ROAD_WIDTH_FEATURES
)


if __name__ == "__main__":
    runner.main()
