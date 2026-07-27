"""Iteration 035: add leakage-safe road-cell-by-month histories."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 35
runner.PARENT_ITERATION = 31
runner.SINGLE_CHANGE = "add expanding road-cell-by-calendar-month history rates"
runner.MONTHLY_HISTORY = True
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_035"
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
runner.ALL_FEATURES.extend(
    runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES + runner.MONTHLY_FEATURES
)


if __name__ == "__main__":
    runner.main()
