"""Iteration 010: sweep a history burn-in for leakage-safe training rates."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.constrained import (
    evaluate_predictions,
    find_best_operating_point,
    moving_block_bootstrap_ci,
)
from src.features.baseline_features import FEATURE_COLUMNS


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_010"
RATE_COLUMNS = FEATURE_COLUMNS[:4]
CUTOFFS = (2012, 2014, 2016, 2018)


def main() -> None:
    started = time.perf_counter()
    train = pd.read_parquet(SPLITS_DIR / "train_featured.parquet")
    val = pd.read_parquet(SPLITS_DIR / "val_featured.parquet")
    rates = pd.read_parquet(
        REPO_ROOT / "experiments" / "iter_009" / "train_expanding_rates.parquet"
    )
    train.loc[:, RATE_COLUMNS] = rates.to_numpy()

    rows = []
    fitted = {}
    for cutoff in CUTOFFS:
        mask = train["window_start"].dt.year >= cutoff
        subset = train.loc[mask]
        scaler = StandardScaler()
        x_train = scaler.fit_transform(subset[FEATURE_COLUMNS])
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )
        fit_started = time.perf_counter()
        model.fit(x_train, subset["label"])
        fit_seconds = time.perf_counter() - fit_started
        val_score = model.predict_proba(scaler.transform(val[FEATURE_COLUMNS]))[:, 1]
        default = evaluate_predictions(
            val["label"], val_score, val["has_fatal"], val["has_injury"], 0.5
        )
        best = find_best_operating_point(
            val["label"], val_score, val["has_fatal"], val["has_injury"]
        )
        rows.append(
            {
                "cutoff_year": cutoff,
                "training_rows": int(mask.sum()),
                "fit_seconds": fit_seconds,
                **{f"default_{key}": value for key, value in default.to_dict().items()},
                "best_feasible_threshold": None if best is None else best.threshold,
                "best_feasible_fatal_recall": None if best is None else best.recall_fatal,
                "best_feasible_precision": None if best is None else best.precision,
                "best_feasible_flag_rate": None if best is None else best.flag_rate,
            }
        )
        fitted[cutoff] = model, scaler, val_score, best

    feasible = [row for row in rows if row["best_feasible_threshold"] is not None]
    winner = None
    if feasible:
        winner = max(
            feasible,
            key=lambda row: (
                row["best_feasible_fatal_recall"],
                row["default_recall_combined"],
                row["best_feasible_precision"],
            ),
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "burn_in_sweep.csv", index=False)
    report = {
        "schema_version": "1.0",
        "iter_id": "iter_010",
        "single_change": "Earliest leakage-safe training window year",
        "cutoffs_tested": list(CUTOFFS),
        "results": rows,
        "winner": winner,
        "decision": "accepted" if winner else "rejected",
        "benchmark_used": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    if winner:
        cutoff = winner["cutoff_year"]
        model, scaler, val_score, best = fitted[cutoff]
        joblib.dump(model, OUTPUT_DIR / "model.pkl")
        joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
        score_frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
        score_frame["score"] = val_score
        report["winner_moving_block_bootstrap_95ci"] = moving_block_bootstrap_ci(
            score_frame,
            threshold=best.threshold,
            n_resamples=1_000,
            block_length=5,
            random_state=42,
        )
        pd.DataFrame(
            {"window_start": val["window_start"], "score": val_score}
        ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
