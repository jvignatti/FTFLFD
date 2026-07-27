"""Iteration 032: upweight fatal windows in the curvature-aware model."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 32
runner.PARENT_ITERATION = 31
runner.SINGLE_CHANGE = "fatal-positive loss multiplier 1 -> 10"
runner.FATAL_WEIGHT_MULTIPLIER = 10.0
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_032"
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
runner.ALL_FEATURES.extend(runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES)


if __name__ == "__main__":
    runner.main()
