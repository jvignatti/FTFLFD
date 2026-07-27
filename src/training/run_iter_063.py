"""Iteration 063: retain only broad spatial KDE surfaces."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 63
runner.PARENT_ITERATION = 62
runner.SINGLE_CHANGE = "prune narrow KDE; retain broad fatal and all-crash surfaces"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_063"
runner.SPATIAL_KDE = True
runner.SPATIAL_KDE_FEATURES = ["fatal_kde_sigma_6", "all_kde_sigma_3"]
runner.ALL_FEATURES.extend(runner.SPATIAL_KDE_FEATURES)


if __name__ == "__main__":
    runner.main()
