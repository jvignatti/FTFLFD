"""Iteration 058: retain only informative intersection structure variables."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 58
runner.PARENT_ITERATION = 57
runner.SINGLE_CHANGE = "prune sparse intersection flags; retain density and approach angles"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_058"
runner.INTERSECTION_INVENTORY_FEATURES.extend(
    [
        "intersection_node_count",
        "intersection_count",
        "intersection_angle_mean",
        "intersection_angle_min",
    ]
)
runner.ALL_FEATURES.extend(runner.INTERSECTION_INVENTORY_FEATURES)


if __name__ == "__main__":
    runner.main()
