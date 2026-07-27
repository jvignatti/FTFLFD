"""Iteration 023: train the road-attribute LightGBM directly on fatal windows."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 23
runner.PARENT_ITERATION = 22
runner.SINGLE_CHANGE = "combined FSI target -> fatal-window target"
runner.TARGET_COLUMN = "has_fatal"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_023"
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
