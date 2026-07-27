"""Iteration 037: add pre-cutoff road-width design to curvature and terrain."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 37
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add pre-2020 lane, median, and shoulder design bundle"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_037"
runner.ROAD_WIDTH_FEATURES.extend(
    [
        "width_through_lanes_max",
        "width_total_lanes_max",
        "width_median_mean",
        "width_shoulder_right_mean",
        "width_shoulder_left_mean",
        "width_divided_fraction",
        "width_record_count",
        "has_precutoff_width",
    ]
)
runner.ALL_FEATURES.extend(runner.ROAD_WIDTH_FEATURES)


if __name__ == "__main__":
    runner.main()
