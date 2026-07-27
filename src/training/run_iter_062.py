"""Iteration 062: leakage-safe multi-scale spatial crash KDE."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 62
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add strictly-prior multi-scale Gaussian crash density"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_062"
runner.SPATIAL_KDE = True
runner.ALL_FEATURES.extend(runner.SPATIAL_KDE_FEATURES)


if __name__ == "__main__":
    runner.main()
