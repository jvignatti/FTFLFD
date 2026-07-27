"""Reproduce the locked logistic baseline without overwriting history.

This command writes only to ``experiments/baseline_reproduction_20260726``.
It exists because the tracked iter_001 model was overwritten during a later
phase and no longer reproduces the metrics recorded for iteration 001.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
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
OUTPUT_DIR = REPO_ROOT / "experiments" / "baseline_reproduction_20260726"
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
    train = pd.read_parquet(train_path)
    val = pd.read_parquet(val_path)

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
    joblib.dump(model, OUTPUT_DIR / "model.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    pd.DataFrame(
        {"window_start": val["window_start"], "score": val_score}
    ).to_parquet(OUTPUT_DIR / "val_scores.parquet", index=False)

    status = git_output("status", "--porcelain")
    report = {
        "schema_version": "1.0",
        "purpose": "Clean reproduction of the locked iter_001 specification",
        "model": "LogisticRegression",
        "hyperparameters": {
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": RANDOM_SEED,
        },
        "features": FEATURE_COLUMNS,
        "threshold": 0.5,
        "train": train_metrics.to_dict(),
        "val": val_metrics.to_dict(),
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "val_moving_block_bootstrap_95ci": confidence_intervals,
        "bootstrap": {
            "method": "circular moving-block bootstrap over window_start cycles",
            "block_length_cycles": 5,
            "cycle_step_days": 7,
            "resamples": 1_000,
            "random_state": RANDOM_SEED,
        },
        "runtime_seconds": {
            "fit": fit_seconds,
            "score": score_seconds,
            "total": time.perf_counter() - started,
        },
        "lineage": {
            "train_featured_sha256": sha256(train_path),
            "val_featured_sha256": sha256(val_path),
            "git_commit_sha": git_output("rev-parse", "HEAD"),
            "git_dirty": bool(status),
            "git_status": status.splitlines(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
        },
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True,
        encoding="utf-8",
    )
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(frozen, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
