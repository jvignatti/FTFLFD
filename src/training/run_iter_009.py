"""Iteration 009: replace leaked training rates with expanding as-of rates.

Exactly one modeling variable changes from the reproduced baseline: the four
segment-rate features for training rows are computed using only crashes before
each row's prediction time. Validation still uses rates learned from the full
training period, matching the information available for a 2020 deployment.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluation.constrained import (
    evaluate_predictions,
    find_best_operating_point,
    moving_block_bootstrap_ci,
)
from src.features.baseline_features import (
    FEATURE_COLUMNS,
    compute_expanding_segment_rates,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_009"
RATE_COLUMNS = FEATURE_COLUMNS[:4]
RANDOM_SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8"
    ).strip()


def main() -> None:
    started = time.perf_counter()
    train_path = SPLITS_DIR / "train_featured.parquet"
    val_path = SPLITS_DIR / "val_featured.parquet"
    crash_path = SPLITS_DIR / "train.parquet"
    train = pd.read_parquet(train_path)
    val = pd.read_parquet(val_path)
    crashes = pd.read_parquet(
        crash_path, columns=["segment_id", "event_date", "severity_class"]
    )

    feature_started = time.perf_counter()
    expanding_rates = compute_expanding_segment_rates(train, crashes)
    train.loc[:, RATE_COLUMNS] = expanding_rates.to_numpy()
    feature_seconds = time.perf_counter() - feature_started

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

    score_started = time.perf_counter()
    train_score = model.predict_proba(x_train)[:, 1]
    val_score = model.predict_proba(scaler.transform(val[FEATURE_COLUMNS]))[:, 1]
    score_seconds = time.perf_counter() - score_started
    train_metrics = evaluate_predictions(
        train["label"], train_score, train["has_fatal"], train["has_injury"], 0.5
    )
    val_metrics = evaluate_predictions(
        val["label"], val_score, val["has_fatal"], val["has_injury"], 0.5
    )
    best = find_best_operating_point(
        val["label"], val_score, val["has_fatal"], val["has_injury"]
    )
    ci_frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
    ci_frame["score"] = val_score
    confidence_intervals = moving_block_bootstrap_ci(
        ci_frame,
        threshold=0.5,
        n_resamples=1_000,
        block_length=5,
        random_state=RANDOM_SEED,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rates_path = OUTPUT_DIR / "train_expanding_rates.parquet"
    expanding_rates.to_parquet(rates_path, index=False)
    joblib.dump(model, OUTPUT_DIR / "model.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    pd.DataFrame(
        {"window_start": val["window_start"], "score": val_score}
    ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)
    pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "coefficient": model.coef_[0],
            "abs_coefficient": np.abs(model.coef_[0]),
        }
    ).sort_values("abs_coefficient", ascending=False).to_csv(
        OUTPUT_DIR / "feature_importance.csv", index=False
    )

    status = git_output("status", "--porcelain")
    baseline_path = REPO_ROOT / "experiments" / "baseline_reproduction_20260726" / "metrics.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0",
        "iter_id": "iter_009",
        "single_change": "Training segment rates: full-period aggregate -> expanding as-of-window aggregate",
        "model": "LogisticRegression",
        "threshold": 0.5,
        "train": train_metrics.to_dict(),
        "val": val_metrics.to_dict(),
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "val_moving_block_bootstrap_95ci": confidence_intervals,
        "delta_vs_reproduced_baseline": {
            key: val_metrics.to_dict()[key] - baseline["val"][key]
            for key in (
                "recall_combined",
                "recall_fatal",
                "recall_injury",
                "precision",
                "f1",
                "flag_rate",
            )
        },
        "decision": "pending",
        "runtime_seconds": {
            "feature_engineering": feature_seconds,
            "fit": fit_seconds,
            "score": score_seconds,
            "total": time.perf_counter() - started,
        },
        "lineage": {
            "train_featured_sha256": sha256(train_path),
            "val_featured_sha256": sha256(val_path),
            "train_crashes_sha256": sha256(crash_path),
            "train_expanding_rates_sha256": sha256(rates_path),
            "git_commit_sha": git_output("rev-parse", "HEAD"),
            "git_dirty": bool(status),
            "git_status": status.splitlines(),
            "random_seed": RANDOM_SEED,
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
        },
    }
    passes = val_metrics.feasible
    improves_fatal = report["delta_vs_reproduced_baseline"]["recall_fatal"] >= 0.005
    report["decision"] = "accepted" if passes and improves_fatal else "rejected"
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    config = {
        "iter_id": "iter_009",
        "date": "2026-07-26",
        "predecessor": "baseline_reproduction_20260726",
        "model_class": "LogisticRegression",
        "hyperparameters": {
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": RANDOM_SEED,
        },
        "active_features": FEATURE_COLUMNS,
        "threshold": 0.5,
        "feature_change": report["single_change"],
        "benchmark_used": False,
    }
    (OUTPUT_DIR / "config_snapshot.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True, encoding="utf-8"
    )
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(frozen, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
