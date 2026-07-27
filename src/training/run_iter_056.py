"""Iteration 056: add historical vertical-road geometry to the champion."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 56
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add quality-controlled 2012-2013 vertical-curve inventory"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_056"
runner.VERTICAL_CURVE_FEATURES.extend(
    [
        "vertical_record_count",
        "vertical_curve_fraction",
        "vertical_crest_fraction",
        "vertical_sag_fraction",
        "vertical_length_sum",
        "vertical_abs_slope_mean",
        "vertical_abs_slope_max",
        "vertical_grade_change_mean",
        "vertical_grade_change_max",
        "vertical_k_mean",
        "vertical_k_min",
        "has_vertical_inventory",
    ]
)
runner.ALL_FEATURES.extend(runner.VERTICAL_CURVE_FEATURES)


if __name__ == "__main__":
    runner.main()
