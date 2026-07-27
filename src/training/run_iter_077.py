"""Iteration 077: directly classify fatal windows on the full training panel."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 77
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "combined-injury target -> direct fatal-window target"
runner.MODEL_KIND = "fatal_binary"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_077"


if __name__ == "__main__":
    runner.main()
