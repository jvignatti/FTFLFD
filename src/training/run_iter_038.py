"""Iteration 038: add ARAN terrain elevation level and range."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 38
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add ARAN GPS elevation level and within-cell range"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_038"
elevation_features = [
    "aran_elevation_mean",
    "aran_elevation_min",
    "aran_elevation_max",
    "aran_elevation_range",
]
runner.ARAN_FEATURES.extend(elevation_features)
runner.ALL_FEATURES.extend(elevation_features)


if __name__ == "__main__":
    runner.main()
