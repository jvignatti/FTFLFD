"""Iteration 065: compute-bounded fatal-aware LambdaRank screen."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 65
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "binary log-loss -> 50-tree fatal-aware LambdaRank screen"
runner.MODEL_KIND = "lambdarank"
runner.RANK_FATAL_GAIN = 5
runner.RANK_TRUNCATION_LEVEL = 1_500
runner.N_ESTIMATORS = 50
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_065"


if __name__ == "__main__":
    runner.main()
