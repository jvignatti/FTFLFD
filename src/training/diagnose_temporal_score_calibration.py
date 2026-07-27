"""Evaluate leakage-safe score normalization across prediction cycles."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from src.evaluation.constrained import find_best_operating_point
from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_road_grid_universe,
    generate_universe_windows,
)


ROOT = Path(__file__).resolve().parents[2]
ITERATIONS = (70, 72, 75)


def evaluate(frame: pd.DataFrame, score: pd.Series, name: str) -> dict[str, object]:
    point = find_best_operating_point(
        frame["label"],
        score.to_numpy(),
        frame["has_fatal"],
        frame["has_injury"],
        fatal_recall_floor=0.0,
    )
    assert point is not None
    return {"calibration": name, **point.to_dict()}


def main() -> None:
    roads = gpd.read_file(ROOT / "data/raw/vtrans_centerline/Trans_RDS.shp")
    universe = build_road_grid_universe(roads)
    crashes = assign_road_grid_segments(
        pd.read_parquet(ROOT / "data/splits/val.parquet"), universe
    )
    frame = generate_universe_windows(
        crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )[["window_start", "segment_id", "label", "has_fatal", "has_injury"]]
    results: list[dict[str, object]] = []
    for iteration in ITERATIONS:
        scores = pd.read_parquet(
            ROOT / f"experiments/iter_{iteration:03d}/val_scores.parquet"
        )
        work = frame.merge(
            scores, on=["window_start", "segment_id"], validate="one_to_one"
        )
        cycle_rank = work.groupby("window_start")["score"].rank(pct=True)
        month_rank = work.groupby(work["window_start"].dt.month)["score"].rank(pct=True)
        year_rank = work.groupby(work["window_start"].dt.year)["score"].rank(pct=True)
        calibrations = {
            "raw": work["score"],
            "cycle_percentile": cycle_rank,
            "month_percentile": month_rank,
            "year_percentile": year_rank,
        }
        for name, score in calibrations.items():
            result = {"iteration": iteration, **evaluate(work, score, name)}
            results.append(result)
            print(result)
    output = ROOT / "experiments/temporal_score_calibration_diagnostic.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
