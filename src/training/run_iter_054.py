"""Iteration 054: benchmark the official historical VTrans curve inventory."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 54
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add official September 2017 VTrans horizontal-curve inventory"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_054"
runner.CURVE_INVENTORY_FEATURES.extend(
    [
        "curve_inventory_piece_count",
        "curve_inventory_degree_mean",
        "curve_inventory_degree_max",
        "curve_inventory_inverse_radius_mean",
        "curve_inventory_inverse_radius_max",
        "curve_inventory_length_sum",
        "curve_inventory_curve_fraction",
        "curve_inventory_compound_fraction",
        "curve_inventory_sharp_fraction",
        "has_curve_inventory",
    ]
)
runner.ALL_FEATURES.extend(runner.CURVE_INVENTORY_FEATURES)


if __name__ == "__main__":
    runner.main()
