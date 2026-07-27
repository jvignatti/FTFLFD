"""Iteration 066: stronger fatal gain in the compute-bounded ranker."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 66
runner.PARENT_ITERATION = 65
runner.SINGLE_CHANGE = "LambdaRank fatal gain 5 -> 20 with 100 trees"
runner.MODEL_KIND = "lambdarank"
runner.RANK_FATAL_GAIN = 20
runner.RANK_TRUNCATION_LEVEL = 1_500
runner.N_ESTIMATORS = 100
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_066"


if __name__ == "__main__":
    runner.main()
