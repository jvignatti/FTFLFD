"""Iteration 028: add road geometry and topology to the spatial LightGBM."""

from pathlib import Path

from src.training import run_iter_020 as runner


runner.ITERATION = 28
runner.PARENT_ITERATION = 24
runner.SINGLE_CHANGE = "add road geometry and topology feature bundle"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_028"
runner.EXTRA_STATIC_FEATURES.extend(
    [
        "road_length_km",
        "road_piece_count",
        "state_road_fraction",
        "intersection_count",
        "funcl_1_2_fraction",
        "funcl_3_4_fraction",
        "nhs_road_fraction",
        "speed_limit_known_fraction",
        "speed_limit_max",
    ]
)
runner.SPATIAL_FEATURES.extend(["grid_row", "grid_col"])
runner.ALL_FEATURES.extend(runner.EXTRA_STATIC_FEATURES + runner.SPATIAL_FEATURES)


if __name__ == "__main__":
    runner.main()
