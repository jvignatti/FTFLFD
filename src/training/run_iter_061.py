"""Iteration 061: pool history along end-to-end signed-road corridors."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 61
runner.PARENT_ITERATION = 60
runner.SINGLE_CHANGE = "town-route -> end-to-end signed-route corridor pooling"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_061"
runner.CORRIDOR_HISTORY = True
runner.CORRIDOR_ID_COLUMN = "network_corridor_id"
runner.ALL_FEATURES.extend(runner.CORRIDOR_FEATURES)


if __name__ == "__main__":
    runner.main()
