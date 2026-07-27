"""Iteration 011: severity-aware sample-weight sweep for fatal windows."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.constrained import (
    evaluate_predictions,
    find_best_operating_point,
    moving_block_bootstrap_ci,
)
from src.features.baseline_features import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
OUTPUT = ROOT / "experiments" / "iter_011"
RATE_COLUMNS = FEATURE_COLUMNS[:4]
MULTIPLIERS = (1.0, 2.0, 5.0, 10.0, 20.0)


def main() -> None:
    started = time.perf_counter()
    train = pd.read_parquet(SPLITS / "train_featured.parquet")
    val = pd.read_parquet(SPLITS / "val_featured.parquet")
    rates = pd.read_parquet(ROOT / "experiments" / "iter_009" / "train_expanding_rates.parquet")
    train.loc[:, RATE_COLUMNS] = rates.to_numpy()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURE_COLUMNS])
    x_val = scaler.transform(val[FEATURE_COLUMNS])

    rows = []
    fitted = {}
    for multiplier in MULTIPLIERS:
        sample_weight = np.ones(len(train), dtype=float)
        sample_weight[train["has_fatal"].to_numpy(dtype=bool)] = multiplier
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )
        fit_started = time.perf_counter()
        model.fit(x_train, train["label"], sample_weight=sample_weight)
        fit_seconds = time.perf_counter() - fit_started
        score = model.predict_proba(x_val)[:, 1]
        default = evaluate_predictions(
            val["label"], score, val["has_fatal"], val["has_injury"], 0.5
        )
        best = find_best_operating_point(
            val["label"], score, val["has_fatal"], val["has_injury"]
        )
        rows.append(
            {
                "fatal_sample_weight_multiplier": multiplier,
                "fit_seconds": fit_seconds,
                **{f"default_{key}": value for key, value in default.to_dict().items()},
                **(
                    {
                        "best_feasible_threshold": None,
                        "best_feasible_recall_combined": None,
                        "best_feasible_recall_fatal": None,
                        "best_feasible_precision": None,
                        "best_feasible_flag_rate": None,
                    }
                    if best is None
                    else {
                        "best_feasible_threshold": best.threshold,
                        "best_feasible_recall_combined": best.recall_combined,
                        "best_feasible_recall_fatal": best.recall_fatal,
                        "best_feasible_precision": best.precision,
                        "best_feasible_flag_rate": best.flag_rate,
                    }
                ),
            }
        )
        fitted[multiplier] = model, score, best

    feasible = [row for row in rows if row["best_feasible_threshold"] is not None]
    winner = (
        max(
            feasible,
            key=lambda row: (
                row["best_feasible_recall_fatal"],
                row["best_feasible_recall_combined"],
                row["best_feasible_precision"],
                -row["best_feasible_flag_rate"],
            ),
        )
        if feasible
        else None
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "fatal_weight_sweep.csv", index=False)
    report = {
        "schema_version": "1.0",
        "iter_id": "iter_011",
        "single_change": "Fatal-positive sample-weight multiplier",
        "multipliers": list(MULTIPLIERS),
        "results": rows,
        "winner": winner,
        "decision": "accepted" if winner else "rejected",
        "benchmark_used": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    if winner:
        multiplier = winner["fatal_sample_weight_multiplier"]
        model, score, best = fitted[multiplier]
        joblib.dump(model, OUTPUT / "model.pkl")
        joblib.dump(scaler, OUTPUT / "scaler.pkl")
        score_frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
        score_frame["score"] = score
        report["winner_moving_block_bootstrap_95ci"] = moving_block_bootstrap_ci(
            score_frame,
            threshold=best.threshold,
            n_resamples=1_000,
            block_length=5,
            random_state=42,
        )
        pd.DataFrame({"window_start": val["window_start"], "score": score}).to_parquet(
            OUTPUT / "val_scores.parquet", index=False
        )
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
