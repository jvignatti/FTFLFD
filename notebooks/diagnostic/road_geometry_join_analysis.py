"""Gate 1/2 diagnostic for coordinate-joined VTrans functional class."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_selection import mutual_info_classif

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.road_context import load_road_centerlines, join_crashes_to_nearest_road  # noqa: E402


def main() -> None:
    crashes = pd.read_parquet(ROOT / "data" / "splits" / "train.parquet")
    roads = load_road_centerlines()
    joined = join_crashes_to_nearest_road(crashes, roads, max_distance_meters=50)
    matched = joined["FUNCL"].notna()
    fatal = joined["severity_class"].eq("fatal")

    windows = pd.read_parquet(ROOT / "data" / "splits" / "train_featured.parquet")
    candidates = {}
    for column in (
        "FUNCL",
        "AOTCLASS",
        "RPCCLASS",
        "NHS",
        "UA",
        "SURFACETYP",
        "ONEWAY",
        "Facility_T",
        "SPEEDLIMIT",
    ):
        usable = joined[column].notna() & joined["segment_id"].notna()
        mapping = joined.loc[usable].groupby("segment_id")[column].agg(
            lambda values: values.mode().iloc[0]
        )
        window_values = windows["segment_id"].map(mapping)
        coverage = float(window_values.notna().mean())
        encoded = window_values.fillna("__MISSING__").astype(str).astype("category").cat.codes
        mi = float(
            mutual_info_classif(
                encoded.to_frame(),
                windows["label"],
                discrete_features=True,
                random_state=42,
            )[0]
        )
        candidates[column] = {
            "coverage_training_windows": coverage,
            "mutual_information_training_label": mi,
            "gate_1_pass": coverage >= 0.95,
            "gate_2_pass": mi > 0.01,
            "segments_mapped": int(len(mapping)),
        }

    distances = joined.loc[matched, "road_distance_meters"]
    report = {
        "source": "Official VTrans Trans_RDS.zip archive",
        "join": "nearest centerline in EPSG:32145, maximum 50 meters",
        "crash_rows": len(joined),
        "coverage_all_crashes": float(matched.mean()),
        "coverage_fatal_crashes": float(matched[fatal].mean()),
        "candidates": candidates,
        "distance_meters": {
            "median": float(distances.median()),
            "p95": float(distances.quantile(0.95)),
            "p99": float(distances.quantile(0.99)),
            "max": float(distances.max()),
        },
        "road_features": int(len(roads)),
        "gate_3_run": False,
    }
    output = ROOT / "experiments" / "road_geometry_join_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
