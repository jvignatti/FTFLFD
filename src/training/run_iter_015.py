"""Iteration 015: add fully covered road geometry and topology features."""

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

from src.evaluation.constrained import (
    find_best_operating_point,
    moving_block_bootstrap_ci,
)
from src.features.baseline_features import (
    FEATURE_COLUMNS,
    add_calendar_features,
    compute_expanding_segment_rates,
    compute_segment_rates,
)
from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_road_grid_static_features,
    build_road_grid_universe,
    generate_universe_windows,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ROAD_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_015"
RANDOM_SEED = 42
GEOMETRY_FEATURES = [
    "road_length_km",
    "road_piece_count",
    "intersection_count",
]
ALL_FEATURES = FEATURE_COLUMNS + GEOMETRY_FEATURES


def main() -> None:
    started = time.perf_counter()
    roads = gpd.read_file(ROAD_PATH)
    universe = build_road_grid_universe(roads)
    geometry = build_road_grid_static_features(roads, universe)
    train_crashes = assign_road_grid_segments(
        pd.read_parquet(SPLITS_DIR / "train.parquet"), universe
    )
    val_crashes = assign_road_grid_segments(
        pd.read_parquet(SPLITS_DIR / "val.parquet"), universe
    )
    train = generate_universe_windows(
        train_crashes, universe, pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31")
    )
    val = generate_universe_windows(
        val_crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )

    train_rates = compute_expanding_segment_rates(train, train_crashes)
    for column in train_rates:
        train[column] = train_rates[column].to_numpy()
    train = train.merge(geometry, on="segment_id", how="left", validate="many_to_one")
    train = add_calendar_features(train)
    train["segment_type_is_grid"] = 1

    static_rates = compute_segment_rates(train_crashes).drop(columns="segment_type")
    val = val.merge(static_rates, on="segment_id", how="left", validate="many_to_one")
    val = val.merge(geometry, on="segment_id", how="left", validate="many_to_one")
    val[FEATURE_COLUMNS[:4]] = val[FEATURE_COLUMNS[:4]].fillna(0.0)
    val = add_calendar_features(val)
    val["segment_type_is_grid"] = 1

    gate = {
        feature: {
            "coverage": float(train[feature].notna().mean()),
            "spearman_with_label": float(
                train[feature].corr(train["label"], method="spearman")
            ),
        }
        for feature in GEOMETRY_FEATURES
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
    best = find_best_operating_point(
        val["label"], score, val["has_fatal"], val["has_injury"]
    )
    precision_budget = find_best_operating_point(
        val["label"],
        score,
        val["has_fatal"],
        val["has_injury"],
        fatal_recall_floor=0.0,
    )
    confidence_intervals = None
    if best is not None:
        ci_frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
        ci_frame["score"] = score
        confidence_intervals = moving_block_bootstrap_ci(
            ci_frame,
            threshold=best.threshold,
            n_resamples=1_000,
            block_length=5,
            random_state=RANDOM_SEED,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"window_start": val["window_start"], "segment_id": val["segment_id"], "score": score}
    ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)
    coefficients = {
        feature: float(value)
        for feature, value in zip(ALL_FEATURES, model.coef_[0], strict=True)
    }
    report = {
        "schema_version": "1.0",
        "iteration": 15,
        "single_change": "add fully covered road geometry and topology features",
        "feature_gate": gate,
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "best_under_precision_and_budget": (
            None if precision_budget is None else precision_budget.to_dict()
        ),
        "feasible_point_moving_block_bootstrap_95ci": confidence_intervals,
        "coefficients_standardized": coefficients,
        "accepted": best is not None,
        "decision": "retain" if best is not None else "reject",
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
