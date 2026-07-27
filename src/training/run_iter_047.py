"""Iteration 047: add strictly prior fatal counts to recent histories."""

from pathlib import Path

from src.training import run_iter_046 as configured


runner = configured.runner
runner.ITERATION = 47
runner.PARENT_ITERATION = 46
runner.SINGLE_CHANGE = "add strictly prior 30/90/365-day fatal crash counts"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_047"
fatal_recent = [f"recent_{days}d_fatal_count" for days in (30, 90, 365)]
runner.ROLLING_FEATURES.extend(fatal_recent)
runner.ALL_FEATURES.extend(fatal_recent)


if __name__ == "__main__":
    runner.main()
