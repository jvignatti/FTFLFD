"""Iteration 021: add full-grid road peer-group composition features."""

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
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_021"
RANDOM_SEED = 42
PEER_FEATURES = [
    "funcl_unclassified_fraction",
    "funcl_1_2_fraction",
    "funcl_3_4_fraction",
    "nhs_road_fraction",
    "speed_limit_known_fraction",
    "speed_limit_max",
]


def main() -> None:
    started = time.perf_counter()
    roads = gpd.read_file(ROAD_PATH)
    universe = build_road_grid_universe(roads)
    peer = build_road_grid_static_features(roads, universe)[
        ["segment_id", *PEER_FEATURES]
    ]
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
    rates = compute_expanding_segment_rates(train, train_crashes)
    for column in rates:
        train[column] = rates[column].to_numpy()
    train = train.merge(peer, on="segment_id", how="left", validate="many_to_one")
    train = add_calendar_features(train)
    train["segment_type_is_grid"] = 1
    static = compute_segment_rates(train_crashes).drop(columns="segment_type")
    val = val.merge(static, on="segment_id", how="left", validate="many_to_one").merge(
        peer, on="segment_id", how="left", validate="many_to_one"
    )
    val[FEATURE_COLUMNS[:4]] = val[FEATURE_COLUMNS[:4]].fillna(0.0)
    val = add_calendar_features(val)
    val["segment_type_is_grid"] = 1
    gate_sample = train.sample(n=min(1_000_000, len(train)), random_state=RANDOM_SEED)
    gate = {
        feature: {
            "coverage": float(train[feature].notna().mean()),
            "sample_spearman_with_label": float(
                gate_sample[feature].corr(gate_sample["label"], method="spearman")
            ),
        }
        for feature in PEER_FEATURES
    }
    selected = [
        feature
        for feature in PEER_FEATURES
        if gate[feature]["coverage"] >= 0.95
        and abs(gate[feature]["sample_spearman_with_label"]) > 0.05
    ]
    if not selected:
        raise RuntimeError("No peer-group feature passed Gate 2")
    all_features = FEATURE_COLUMNS + selected
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[all_features])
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
    score = model.predict_proba(scaler.transform(val[all_features]))[:, 1]
    best = find_best_operating_point(val.label, score, val.has_fatal, val.has_injury)
    constrained = find_best_operating_point(
        val.label, score, val.has_fatal, val.has_injury, fatal_recall_floor=0.0
    )
    intervals = None
    if best is not None:
        frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
        frame["score"] = score
        intervals = moving_block_bootstrap_ci(
            frame,
            threshold=best.threshold,
            n_resamples=1_000,
            block_length=5,
            random_state=RANDOM_SEED,
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"window_start": val.window_start, "segment_id": val.segment_id, "score": score}
    ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)
    report = {
        "schema_version": "1.0",
        "iteration": 21,
        "single_change": "add full-grid road peer-group composition",
        "feature_gate_sample_rows": len(gate_sample),
        "feature_gate": gate,
        "selected_features": selected,
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "best_under_precision_and_budget": None
        if constrained is None
        else constrained.to_dict(),
        "feasible_point_moving_block_bootstrap_95ci": intervals,
        "accepted": best is not None,
        "decision": "retain" if best is not None else "reject",
        "runtime_seconds": {"fit": fit_seconds, "total": time.perf_counter() - started},
        "lineage": {"random_seed": RANDOM_SEED, "parent_iteration": 12},
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
