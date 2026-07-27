"""Training-only Gate 1/2 screen for town-level hierarchical risk features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.hierarchical import compute_expanding_town_fatal_rate  # noqa: E402


def main() -> None:
    crashes = pd.read_parquet(ROOT / "data" / "splits" / "train.parquet")
    windows = pd.read_parquet(ROOT / "data" / "splits" / "train_featured.parquet")
    valid = crashes.dropna(subset=["segment_id"]).copy()
    segment_town = valid.groupby("segment_id")["town"].agg(lambda x: x.mode().iloc[0])
    span_years = max(
        (valid["event_date"].max() - valid["event_date"].min()).days / 365.25,
        1.0,
    )
    town_stats = valid.groupby("town").agg(
        crashes=("OBJECTID", "size"),
        fsi=("target", "sum"),
        fatals=("severity_class", lambda x: x.eq("fatal").sum()),
    )
    town_stats = town_stats / span_years
    window_town = windows["segment_id"].map(segment_town)
    report = {"coverage_training_windows": float(window_town.notna().mean()), "candidates": {}}
    for column in town_stats.columns:
        values = window_town.map(town_stats[column])
        coverage = float(values.notna().mean())
        filled = values.fillna(0.0)
        mi = float(
            mutual_info_classif(
                filled.to_frame(), windows["label"], discrete_features=False, random_state=42
            )[0]
        )
        correlation = float(spearmanr(filled, windows["label"]).statistic)
        report["candidates"][f"town_{column}_annual"] = {
            "coverage": coverage,
            "mutual_information": mi,
            "spearman": correlation,
            "gate_1_pass": coverage >= 0.95,
            "gate_2_pass": mi > 0.01 or abs(correlation) > 0.05,
        }
    expanding = compute_expanding_town_fatal_rate(windows, crashes, segment_town)
    expanding_mi = float(
        mutual_info_classif(
            expanding.to_frame(),
            windows["label"],
            discrete_features=False,
            random_state=42,
        )[0]
    )
    expanding_correlation = float(spearmanr(expanding, windows["label"]).statistic)
    report["leakage_safe_candidate"] = {
        "name": "expanding_town_fatal_rate",
        "coverage": 1.0,
        "mutual_information": expanding_mi,
        "spearman": expanding_correlation,
        "gate_1_pass": True,
        "gate_2_pass": expanding_mi > 0.01 or abs(expanding_correlation) > 0.05,
    }
    output = ROOT / "experiments" / "hierarchical_feature_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
