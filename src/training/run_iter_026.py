"""Iteration 026: increase spatial LightGBM interaction capacity."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 26
runner.PARENT_ITERATION = 24
runner.SINGLE_CHANGE = "increase tree leaves and reduce minimum leaf observations"
runner.NUM_LEAVES = 127
runner.MIN_CHILD_SAMPLES = 100
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_026"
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
