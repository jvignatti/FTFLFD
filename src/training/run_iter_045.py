"""Iteration 045: add length-weighted robust curvature summaries."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 45
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add length-weighted curvature and curved-road share"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_045"
robust_curve_features = [
    "turn_radians_per_km_weighted",
    "road_sinuosity_weighted",
    "curved_road_fraction",
]
runner.EXTRA_STATIC_FEATURES.extend(robust_curve_features)
runner.ALL_FEATURES.extend(robust_curve_features)


if __name__ == "__main__":
    runner.main()
