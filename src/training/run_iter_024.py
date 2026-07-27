"""Iteration 024: add fixed grid coordinates for nonlinear spatial smoothing."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 24
runner.PARENT_ITERATION = 22
runner.SINGLE_CHANGE = "add fixed grid coordinates for spatial smoothing"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_024"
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
runner.ALL_FEATURES.extend(runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES)


if __name__ == "__main__":
    runner.main()
