"""Iteration 057: add the historical statewide intersection inventory."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 57
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add March 2018 VTrans intersection structure"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_057"
runner.INTERSECTION_INVENTORY_FEATURES.extend(
    [
        "intersection_node_count",
        "intersection_count",
        "intersection_max_legs",
        "intersection_four_plus_count",
        "intersection_complex_count",
        "intersection_interchange_count",
        "intersection_not_at_grade_count",
        "intersection_divided_transition_count",
        "intersection_angle_mean",
        "intersection_angle_min",
        "has_intersection_inventory",
    ]
)
runner.ALL_FEATURES.extend(runner.INTERSECTION_INVENTORY_FEATURES)


if __name__ == "__main__":
    runner.main()
