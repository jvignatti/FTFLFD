"""Iteration 013: add leakage-safe 3x3 neighborhood history rates."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.constrained import find_best_operating_point
from src.features.baseline_features import (
    FEATURE_COLUMNS,
    add_calendar_features,
    compute_expanding_segment_rates,
    compute_segment_rates,
)
from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_road_grid_universe,
    expand_crashes_to_neighbor_segments,
    generate_universe_windows,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ROAD_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_013"
RANDOM_SEED = 42
NEIGHBOR_FEATURES = [
    "neighbor_crash_rate",
    "neighbor_fatal_rate",
    "neighbor_injury_rate",
    "neighbor_pdo_rate",
]
ALL_FEATURES = FEATURE_COLUMNS + NEIGHBOR_FEATURES


def renamed_rates(rates: pd.DataFrame) -> pd.DataFrame:
    return rates.rename(
        columns={
            "segment_crash_rate": "neighbor_crash_rate",
            "segment_fatal_rate": "neighbor_fatal_rate",
            "segment_injury_rate": "neighbor_injury_rate",
            "segment_pdo_rate": "neighbor_pdo_rate",
        }
    )


def main() -> None:
    started = time.perf_counter()
    train_raw = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_raw = pd.read_parquet(SPLITS_DIR / "val.parquet")
    universe = build_road_grid_universe(gpd.read_file(ROAD_PATH))
    train_crashes = assign_road_grid_segments(train_raw, universe)
    val_crashes = assign_road_grid_segments(val_raw, universe)
    train_windows = generate_universe_windows(
        train_crashes, universe, pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31")
    )
    val_windows = generate_universe_windows(
        val_crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )

    segment_train = compute_expanding_segment_rates(train_windows, train_crashes)
    neighbor_crashes = expand_crashes_to_neighbor_segments(train_crashes, universe, radius=1)
    neighbor_train = renamed_rates(
        compute_expanding_segment_rates(train_windows, neighbor_crashes)
    )
    train = train_windows.copy()
    for column in segment_train:
        train[column] = segment_train[column].to_numpy()
    for column in neighbor_train:
        train[column] = neighbor_train[column].to_numpy()
    train = add_calendar_features(train)
    train["segment_type_is_grid"] = 1

    segment_static = compute_segment_rates(train_crashes).drop(columns="segment_type")
    neighbor_static = renamed_rates(
        compute_segment_rates(neighbor_crashes).drop(columns="segment_type")
    )
    val = val_windows.merge(
        segment_static, on="segment_id", how="left", validate="many_to_one"
    ).merge(neighbor_static, on="segment_id", how="left", validate="many_to_one")
    rate_features = FEATURE_COLUMNS[:4] + NEIGHBOR_FEATURES
    val[rate_features] = val[rate_features].fillna(0.0)
    val = add_calendar_features(val)
    val["segment_type_is_grid"] = 1

    gate = {
        column: {
            "coverage": float(train[column].notna().mean()),
            "spearman_with_label": float(train[column].corr(train["label"], method="spearman")),
        }
        for column in NEIGHBOR_FEATURES
    }
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[ALL_FEATURES])
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_SEED,
    )
    fit_started = time.perf_counter()
    model.fit(x_train, train["label"])
    fit_seconds = time.perf_counter() - fit_started
    score = model.predict_proba(scaler.transform(val[ALL_FEATURES]))[:, 1]

    best_feasible = find_best_operating_point(
        val["label"], score, val["has_fatal"], val["has_injury"]
    )
    best_precision_budget = find_best_operating_point(
        val["label"],
        score,
        val["has_fatal"],
        val["has_injury"],
        fatal_recall_floor=0.0,
    )
    baseline_scores = pd.read_parquet(OUTPUT_DIR.parent / "iter_012" / "val_scores.parquet")
    baseline_best_precision_budget = find_best_operating_point(
        val["label"],
        baseline_scores["score"],
        val["has_fatal"],
        val["has_injury"],
        fatal_recall_floor=0.0,
    )

    accepted = (
        best_feasible is not None
        or (
            best_precision_budget is not None
            and baseline_best_precision_budget is not None
            and best_precision_budget.recall_fatal
            >= baseline_best_precision_budget.recall_fatal + 0.005
        )
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0",
        "iteration": 13,
        "single_change": "add 3x3 leakage-safe spatial neighborhood history rates",
        "feature_gate": gate,
        "best_feasible_operating_point": (
            None if best_feasible is None else best_feasible.to_dict()
        ),
        "best_under_precision_and_budget": (
            None if best_precision_budget is None else best_precision_budget.to_dict()
        ),
        "iter_012_best_under_precision_and_budget": (
            None
            if baseline_best_precision_budget is None
            else baseline_best_precision_budget.to_dict()
        ),
        "incremental_fatal_recall": (
            None
            if best_precision_budget is None or baseline_best_precision_budget is None
            else best_precision_budget.recall_fatal
            - baseline_best_precision_budget.recall_fatal
        ),
        "accepted": accepted,
        "decision": "retain" if accepted else "reject",
        "runtime_seconds": {"fit": fit_seconds, "total": time.perf_counter() - started},
        "lineage": {"random_seed": RANDOM_SEED, "parent_iteration": 12},
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True, encoding="utf-8"
    )
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(frozen, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
