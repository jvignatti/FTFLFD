"""Iteration 064: window-grouped LambdaRank with fatal relevance gain."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 64
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "binary log-loss -> window-grouped fatal-aware LambdaRank"
runner.MODEL_KIND = "lambdarank"
runner.RANK_FATAL_GAIN = 5
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_064"


if __name__ == "__main__":
    runner.main()
