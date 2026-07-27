"""Iteration 022: add official road peer-group attributes to AADT LightGBM."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 22
runner.PARENT_ITERATION = 20
runner.SINGLE_CHANGE = "add official road class and speed attributes"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_022"
runner.EXTRA_STATIC_FEATURES.extend(
    [
        "funcl_1_2_fraction",
        "funcl_3_4_fraction",
        "nhs_road_fraction",
        "speed_limit_known_fraction",
        "speed_limit_max",
    ]
)
runner.ALL_FEATURES.extend(runner.EXTRA_STATIC_FEATURES)


if __name__ == "__main__":
    runner.main()
