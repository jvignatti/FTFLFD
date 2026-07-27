"""Iteration 055: use only substantive curves from the 2017 inventory."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 55
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add curve-only length and sharpness from 2017 inventory"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_055"
runner.CURVE_INVENTORY_FEATURES.extend(
    [
        "curve_only_count",
        "curve_only_degree_mean",
        "curve_only_degree_max",
        "curve_only_inverse_radius_mean",
        "curve_only_inverse_radius_max",
        "curve_only_length_sum",
        "curve_only_sharp_length_sum",
        "has_curve_inventory",
    ]
)
runner.ALL_FEATURES.extend(runner.CURVE_INVENTORY_FEATURES)


if __name__ == "__main__":
    runner.main()
