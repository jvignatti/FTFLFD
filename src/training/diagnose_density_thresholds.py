"""Test whether population-density-specific score thresholds add fatal recall."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_grid_census_density_features,
    build_road_grid_universe,
    generate_universe_windows,
)


ROOT = Path(__file__).resolve().parents[2]
ITERATIONS = (70, 72, 75)
DENSITY_CUTS = (25.0, 50.0, 100.0, 250.0)
N_THRESHOLDS = 500


def group_tail_counts(
    score: np.ndarray, label: np.ndarray, fatal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact selected-tail counts at equal-frequency score thresholds."""
    order = np.argsort(score)[::-1]
    positions = np.unique(
        np.rint(np.linspace(0, len(order), N_THRESHOLDS + 1)).astype(int)
    )
    ordered_label = label[order]
    ordered_fatal = fatal[order]
    selected = positions
    positives = np.r_[0, np.cumsum(ordered_label)][positions]
    deaths = np.r_[0, np.cumsum(ordered_fatal)][positions]
    thresholds = np.full(len(positions), np.inf)
    nonempty = positions > 0
    thresholds[nonempty] = score[order[np.maximum(positions[nonempty] - 1, 0)]]
    return selected, positives, deaths, thresholds


def best_group_policy(frame: pd.DataFrame, rural: np.ndarray) -> dict[str, object]:
    """Optimize separate rural and non-rural score tails under global constraints."""
    arrays = []
    for mask in (rural, ~rural):
        arrays.append(
            group_tail_counts(
                frame.loc[mask, "score"].to_numpy(),
                frame.loc[mask, "label"].to_numpy(dtype=np.int8),
                frame.loc[mask, "has_fatal"].to_numpy(dtype=np.int8),
            )
        )
    selected = arrays[0][0][:, None] + arrays[1][0][None, :]
    positives = arrays[0][1][:, None] + arrays[1][1][None, :]
    deaths = arrays[0][2][:, None] + arrays[1][2][None, :]
    precision = np.divide(
        positives, selected, out=np.zeros_like(positives, dtype=float), where=selected > 0
    )
    recall = deaths / frame["has_fatal"].sum()
    flag_rate = selected / len(frame)
    valid = (precision >= 0.05) & (flag_rate <= 0.30)
    index = np.unravel_index(np.argmax(np.where(valid, recall, -1)), recall.shape)
    return {
        "fatal_recall": float(recall[index]),
        "precision": float(precision[index]),
        "flag_rate": float(flag_rate[index]),
        "rural_selected": int(arrays[0][0][index[0]]),
        "nonrural_selected": int(arrays[1][0][index[1]]),
        "rural_threshold": float(arrays[0][3][index[0]]),
        "nonrural_threshold": float(arrays[1][3][index[1]]),
        "feasible": bool(recall[index] >= 0.50),
    }


def main() -> None:
    roads = gpd.read_file(ROOT / "data/raw/vtrans_centerline/Trans_RDS.shp")
    universe = build_road_grid_universe(roads)
    crashes = assign_road_grid_segments(
        pd.read_parquet(ROOT / "data/splits/val.parquet"), universe
    )
    val = generate_universe_windows(
        crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )
    tracts = gpd.read_file(
        ROOT / "data/raw/vermont_census2010_tract_density.gpkg",
        layer="census2010_tract_density",
    )
    density = build_grid_census_density_features(tracts, universe)[
        ["segment_id", "census2010_population_per_km2"]
    ]
    keys = val[["window_start", "segment_id", "label", "has_fatal"]].merge(
        density, on="segment_id", validate="many_to_one"
    )
    results: list[dict[str, object]] = []
    for iteration in ITERATIONS:
        scores = pd.read_parquet(
            ROOT / f"experiments/iter_{iteration:03d}/val_scores.parquet"
        )
        frame = keys.merge(
            scores, on=["window_start", "segment_id"], validate="one_to_one"
        )
        for cutoff in DENSITY_CUTS:
            rural = frame["census2010_population_per_km2"].lt(cutoff).to_numpy()
            result = best_group_policy(frame, rural)
            result.update(
                {
                    "iteration": iteration,
                    "density_cutoff": cutoff,
                    "rural_fraction": float(rural.mean()),
                    "rural_fatal_fraction": float(
                        frame.loc[rural, "has_fatal"].sum() / frame["has_fatal"].sum()
                    ),
                }
            )
            results.append(result)
            print(result)
    output = ROOT / "experiments/density_threshold_diagnostic.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
