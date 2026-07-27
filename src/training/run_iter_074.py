"""Iteration 074: certified pre-2020 speeds on the eligible historical parent."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 74
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "add explicitly pre-2020 certified speed-limit geometry"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_074"
speed_features = [
    "certified_speed_mean",
    "certified_speed_min",
    "certified_speed_max",
    "certified_speed_record_count",
    "certified_speed_range",
    "has_precutoff_speed_certificate",
]
runner.CERTIFIED_SPEED_FEATURES.extend(speed_features)
runner.ALL_FEATURES.extend(speed_features)


if __name__ == "__main__":
    runner.main()
