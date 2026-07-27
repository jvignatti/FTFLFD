"""Iteration 012: replace outcome-selected segments with a fixed road grid."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.constrained import (
    evaluate_predictions,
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
    build_road_grid_universe,
    generate_universe_windows,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ROAD_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_012"
RANDOM_SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_features(
    windows: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    result = windows.copy()
    for column in rates.columns:
        result[column] = rates[column].to_numpy()
    result = add_calendar_features(result)
    result["segment_type_is_grid"] = 1
    return result


def main() -> None:
    started = time.perf_counter()
    train_raw = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_raw = pd.read_parquet(SPLITS_DIR / "val.parquet")
    roads = gpd.read_file(ROAD_PATH)
    universe = build_road_grid_universe(roads)
    train_crashes = assign_road_grid_segments(train_raw, universe)
    val_crashes = assign_road_grid_segments(val_raw, universe)

    train_windows = generate_universe_windows(
        train_crashes,
        universe,
        pd.Timestamp("2010-01-01"),
        pd.Timestamp("2019-12-31"),
    )
    val_windows = generate_universe_windows(
        val_crashes,
        universe,
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2021-12-31"),
    )

    train_rates = compute_expanding_segment_rates(train_windows, train_crashes)
    train = make_features(train_windows, train_rates)

    static_rates = compute_segment_rates(train_crashes)
    val = val_windows.merge(
        static_rates.drop(columns=["segment_type"]),
        on="segment_id",
        how="left",
        validate="many_to_one",
    )
    rate_columns = [
        "segment_crash_rate",
        "segment_fatal_rate",
        "segment_injury_rate",
        "segment_pdo_rate",
    ]
    val[rate_columns] = val[rate_columns].fillna(0.0)
    val = add_calendar_features(val)
    val["segment_type_is_grid"] = 1

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURE_COLUMNS])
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
    score = model.predict_proba(scaler.transform(val[FEATURE_COLUMNS]))[:, 1]

    default = evaluate_predictions(
        val["label"], score, val["has_fatal"], val["has_injury"], 0.5
    )
    best = find_best_operating_point(
        val["label"], score, val["has_fatal"], val["has_injury"]
    )
    budget_threshold = float(np.quantile(score, 0.70))
    at_budget = evaluate_predictions(
        val["label"], score, val["has_fatal"], val["has_injury"], budget_threshold
    )
    ci_frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
    ci_frame["score"] = score
    confidence_intervals = moving_block_bootstrap_ci(
        ci_frame,
        threshold=budget_threshold,
        n_resamples=1_000,
        block_length=5,
        random_state=RANDOM_SEED,
    )

    def coverage(raw: pd.DataFrame, assigned: pd.DataFrame) -> dict[str, float | int]:
        matched = assigned["segment_id"].notna()
        fatal = raw["severity_class"].eq("fatal").to_numpy()
        injury = raw["severity_class"].eq("injury").to_numpy()
        return {
            "rows": len(raw),
            "matched_rows": int(matched.sum()),
            "coverage": float(matched.mean()),
            "fatal_rows": int(fatal.sum()),
            "matched_fatal_rows": int((matched.to_numpy() & fatal).sum()),
            "fatal_coverage": float(matched.to_numpy()[fatal].mean()),
            "injury_coverage": float(matched.to_numpy()[injury].mean()),
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"window_start": val["window_start"], "segment_id": val["segment_id"], "score": score}
    ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)
    report = {
        "schema_version": "1.0",
        "iteration": 12,
        "single_change": "outcome-selected hybrid split universe -> fixed geometry-derived road grid",
        "status": "accepted_evaluation_correction_not_model_promotion",
        "universe": {
            "source": str(ROAD_PATH.relative_to(REPO_ROOT)),
            "source_sha256": sha256(ROAD_PATH),
            "road_features": len(roads),
            "road_grid_cells": len(universe),
            "cell_dimensions_degrees": [0.009, 0.012],
        },
        "coverage": {
            "train": coverage(train_raw, train_crashes),
            "val": coverage(val_raw, val_crashes),
        },
        "observations": {
            "train": len(train),
            "val": len(val),
            "train_positive_rate": float(train["label"].mean()),
            "val_positive_rate": float(val["label"].mean()),
        },
        "model": "LogisticRegression reference specification",
        "features": FEATURE_COLUMNS,
        "default_threshold": default.to_dict(),
        "thirty_percent_budget_threshold": budget_threshold,
        "at_thirty_percent_budget": at_budget.to_dict(),
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "budget_moving_block_bootstrap_95ci": confidence_intervals,
        "runtime_seconds": {
            "fit": fit_seconds,
            "total": time.perf_counter() - started,
        },
        "lineage": {
            "git_commit_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "random_seed": RANDOM_SEED,
        },
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True, encoding="utf-8"
    )
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(frozen, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
