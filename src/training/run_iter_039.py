"""Iteration 039: add stable roadway context and surface composition."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 39
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add urban, one-way, truck-route, and surface context bundle"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_039"
context_features = [
    "one_way_fraction",
    "urban_road_fraction",
    "truck_route_fraction",
    "surface_type_1_fraction",
    "surface_type_2_fraction",
    "surface_type_3_fraction",
    "surface_type_5_fraction",
    "surface_type_6_fraction",
    "surface_type_9_fraction",
]
runner.EXTRA_STATIC_FEATURES.extend(context_features)
runner.ALL_FEATURES.extend(context_features)


if __name__ == "__main__":
    runner.main()
