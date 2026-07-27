"""Iteration 027: add a conditional fatal-severity stage."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 27
runner.PARENT_ITERATION = 24
runner.SINGLE_CHANGE = "single FSI model -> conditional two-stage severity model"
runner.TWO_STAGE_SEVERITY = True
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_027"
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
