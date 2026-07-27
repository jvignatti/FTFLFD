"""Iteration 081: add statewide USGS 3DEP terrain shape."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 81
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "add USGS 3DEP elevation, relief, variability, and grade"
runner.TERRAIN_FEATURES.extend(
    [
        "usgs_elevation_mean_m",
        "usgs_elevation_relief_m",
        "usgs_elevation_std_m",
        "usgs_terrain_grade_percent",
    ]
)
runner.ALL_FEATURES.extend(runner.TERRAIN_FEATURES)
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_081"


if __name__ == "__main__":
    runner.main()
