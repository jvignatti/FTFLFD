"""Iteration 086: final run adding pre-validation forest adjacency."""

from pathlib import Path

from src.training import run_iter_082 as configured


runner = configured.runner
runner.ITERATION = 86
runner.PARENT_ITERATION = 82
runner.SINGLE_CHANGE = "add USGS GAP 2011 forest adjacency and edge context"
runner.GAP_FOREST_FEATURES.extend(
    [
        "usgs_gap_forest_fraction",
        "usgs_gap_center_is_forest",
        "usgs_gap_forest_edge",
    ]
)
runner.ALL_FEATURES.extend(runner.GAP_FOREST_FEATURES)
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_086"


if __name__ == "__main__":
    runner.main()
