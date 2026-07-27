"""Iteration 014: fatal-case weighting on the corrected road universe."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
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
    generate_universe_windows,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ROAD_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_014"
RANDOM_SEED = 42
WEIGHTS = [1, 2, 5, 10, 20]


def main() -> None:
    started = time.perf_counter()
    universe = build_road_grid_universe(gpd.read_file(ROAD_PATH))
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
    train = add_calendar_features(train)
    train["segment_type_is_grid"] = 1

    static_rates = compute_segment_rates(train_crashes).drop(columns="segment_type")
    val = val.merge(static_rates, on="segment_id", how="left", validate="many_to_one")
    val[FEATURE_COLUMNS[:4]] = val[FEATURE_COLUMNS[:4]].fillna(0.0)
    val = add_calendar_features(val)
    val["segment_type_is_grid"] = 1

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURE_COLUMNS])
    x_val = scaler.transform(val[FEATURE_COLUMNS])
    rows = []
    scores = {}
    for multiplier in WEIGHTS:
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_SEED,
        )
        sample_weight = np.ones(len(train), dtype=np.float32)
        sample_weight[train["has_fatal"].to_numpy(dtype=bool)] = multiplier
        fit_started = time.perf_counter()
        model.fit(x_train, train["label"], sample_weight=sample_weight)
        score = model.predict_proba(x_val)[:, 1]
        scores[multiplier] = score
        feasible = find_best_operating_point(
            val["label"], score, val["has_fatal"], val["has_injury"]
        )
        precision_budget = find_best_operating_point(
            val["label"],
            score,
            val["has_fatal"],
            val["has_injury"],
            fatal_recall_floor=0.0,
        )
        rows.append(
            {
                "fatal_weight_multiplier": multiplier,
                "fit_seconds": time.perf_counter() - fit_started,
                "best_feasible": None if feasible is None else feasible.to_dict(),
                "best_precision_budget": (
                    None if precision_budget is None else precision_budget.to_dict()
                ),
            }
        )

    baseline = next(row for row in rows if row["fatal_weight_multiplier"] == 1)
    valid = [row for row in rows if row["best_precision_budget"] is not None]
    best = max(valid, key=lambda row: row["best_precision_budget"]["recall_fatal"])
    baseline_recall = baseline["best_precision_budget"]["recall_fatal"]
    incremental = best["best_precision_budget"]["recall_fatal"] - baseline_recall
    baseline_threshold = baseline["best_precision_budget"]["threshold"]
    candidate_threshold = best["best_precision_budget"]["threshold"]
    cycle = val[["window_start", "label", "has_fatal"]].copy()
    cycle["baseline_flag"] = scores[1] >= baseline_threshold
    cycle["candidate_flag"] = scores[best["fatal_weight_multiplier"]] >= candidate_threshold
    aggregate = cycle.groupby("window_start", sort=True).apply(
        lambda frame: pd.Series(
            {
                "fatal_total": frame["has_fatal"].sum(),
                "baseline_fatal": (frame["has_fatal"].astype(bool) & frame["baseline_flag"]).sum(),
                "candidate_fatal": (frame["has_fatal"].astype(bool) & frame["candidate_flag"]).sum(),
                "baseline_tp": (frame["label"].astype(bool) & frame["baseline_flag"]).sum(),
                "candidate_tp": (frame["label"].astype(bool) & frame["candidate_flag"]).sum(),
                "baseline_flags": frame["baseline_flag"].sum(),
                "candidate_flags": frame["candidate_flag"].sum(),
            }
        ),
        include_groups=False,
    )
    rng = np.random.default_rng(RANDOM_SEED)
    n_cycles = len(aggregate)
    differences = []
    for _ in range(1_000):
        sampled = []
        while len(sampled) < n_cycles:
            start = int(rng.integers(0, n_cycles))
            sampled.extend((start + offset) % n_cycles for offset in range(5))
        draw = aggregate.iloc[sampled[:n_cycles]].sum()
        differences.append(
            {
                "fatal_recall": (
                    draw["candidate_fatal"] - draw["baseline_fatal"]
                ) / draw["fatal_total"],
                "precision": draw["candidate_tp"] / draw["candidate_flags"]
                - draw["baseline_tp"] / draw["baseline_flags"],
            }
        )
    differences = pd.DataFrame(differences)
    paired_ci = {
        column: {
            "lower": float(differences[column].quantile(0.025)),
            "median": float(differences[column].quantile(0.5)),
            "upper": float(differences[column].quantile(0.975)),
        }
        for column in differences
    }
    statistically_supported = paired_ci["fatal_recall"]["lower"] > 0
    accepted = (
        best["best_feasible"] is not None
        or (incremental >= 0.005 and statistically_supported)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0",
        "iteration": 14,
        "single_change": "fatal-positive sample-weight multiplier",
        "weights": rows,
        "selected_multiplier": best["fatal_weight_multiplier"],
        "incremental_fatal_recall": incremental,
        "paired_moving_block_bootstrap_difference_95ci": paired_ci,
        "statistically_supported": statistically_supported,
        "best_feasible_operating_point": best["best_feasible"],
        "accepted": accepted,
        "decision": "retain" if accepted else "reject",
        "runtime_seconds": {"total": time.perf_counter() - started},
        "lineage": {"random_seed": RANDOM_SEED, "parent_iteration": 12},
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "fatal_weight_multiplier": row["fatal_weight_multiplier"],
                **(row["best_precision_budget"] or {}),
            }
            for row in rows
        ]
    ).to_csv(OUTPUT_DIR / "fatal_weight_sweep.csv", index=False)
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True, encoding="utf-8"
    )
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(frozen, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
