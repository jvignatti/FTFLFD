"""Iteration 059: add the historical traffic-research intersection roster."""

from pathlib import Path

from src.training import run_iter_036 as configured


runner = configured.runner
runner.ITERATION = 59
runner.PARENT_ITERATION = 36
runner.SINGLE_CHANGE = "add May 2018 traffic-research intersection exposure"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_059"
runner.TRAFFIC_RESEARCH_FEATURES.extend(
    ["traffic_research_intersection_count", "traffic_research_scheduled_count"]
)
runner.ALL_FEATURES.extend(runner.TRAFFIC_RESEARCH_FEATURES)


if __name__ == "__main__":
    runner.main()
