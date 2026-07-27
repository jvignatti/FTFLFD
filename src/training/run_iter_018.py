"""Iteration 018: add grid-level official AADT exposure features."""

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

from src.evaluation.constrained import find_best_operating_point, moving_block_bootstrap_ci
from src.features.baseline_features import (
    FEATURE_COLUMNS,
    add_calendar_features,
    compute_expanding_segment_rates,
    compute_segment_rates,
)
from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_grid_aadt_features,
    build_road_grid_universe,
    generate_universe_windows,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ROAD_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
AADT_PATH = REPO_ROOT / "data" / "raw" / "vtrans_aadt_geometry.gpkg"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_018"
RANDOM_SEED = 42
AADT_FEATURES = ["log1p_aadt_exposure_km", "has_measured_aadt_link"]
ALL_FEATURES = FEATURE_COLUMNS + AADT_FEATURES


def main() -> None:
    started = time.perf_counter()
    universe = build_road_grid_universe(gpd.read_file(ROAD_PATH))
    aadt = gpd.GeoDataFrame(
        pd.concat(
            [
                gpd.read_file(AADT_PATH, layer="aadt_limited"),
                gpd.read_file(AADT_PATH, layer="aadt_other"),
            ],
            ignore_index=True,
        ),
        crs=4326,
    )
    exposure = build_grid_aadt_features(aadt, universe)
    train_crashes = assign_road_grid_segments(pd.read_parquet(SPLITS_DIR / "train.parquet"), universe)
    val_crashes = assign_road_grid_segments(pd.read_parquet(SPLITS_DIR / "val.parquet"), universe)
    train = generate_universe_windows(
        train_crashes, universe, pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31")
    )
    val = generate_universe_windows(
        val_crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )
    train_rates = compute_expanding_segment_rates(train, train_crashes)
    for column in train_rates:
        train[column] = train_rates[column].to_numpy()
    train = train.merge(exposure, on="segment_id", how="left", validate="many_to_one")
    train = add_calendar_features(train)
    train["segment_type_is_grid"] = 1
    static_rates = compute_segment_rates(train_crashes).drop(columns="segment_type")
    val = val.merge(static_rates, on="segment_id", how="left", validate="many_to_one")
    val = val.merge(exposure, on="segment_id", how="left", validate="many_to_one")
    val[FEATURE_COLUMNS[:4]] = val[FEATURE_COLUMNS[:4]].fillna(0.0)
    val = add_calendar_features(val)
    val["segment_type_is_grid"] = 1

    gate = {
        feature: {
            "coverage": float(train[feature].notna().mean()),
            "spearman_with_label": float(train[feature].corr(train["label"], method="spearman")),
        }
        for feature in AADT_FEATURES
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
    best = find_best_operating_point(val["label"], score, val["has_fatal"], val["has_injury"])
    precision_budget = find_best_operating_point(
        val["label"], score, val["has_fatal"], val["has_injury"], fatal_recall_floor=0.0
    )
    intervals = None
    if best is not None:
        frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
        frame["score"] = score
        intervals = moving_block_bootstrap_ci(
            frame, threshold=best.threshold, n_resamples=1_000, block_length=5, random_state=RANDOM_SEED
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"window_start": val["window_start"], "segment_id": val["segment_id"], "score": score}
    ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)
    report = {
        "schema_version": "1.0",
        "iteration": 18,
        "single_change": "add full-grid official AADT exposure index and measured-link indicator",
        "source_year": 2024,
        "measured_cell_fraction": float(exposure["has_measured_aadt_link"].mean()),
        "feature_gate": gate,
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "best_under_precision_and_budget": None if precision_budget is None else precision_budget.to_dict(),
        "feasible_point_moving_block_bootstrap_95ci": intervals,
        "accepted": best is not None,
        "decision": "retain" if best is not None else "reject",
        "coefficients_standardized": dict(zip(ALL_FEATURES, model.coef_[0].tolist(), strict=True)),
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
