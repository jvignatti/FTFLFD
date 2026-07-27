"""Constraint-aware evaluation for FTFLFD rare-event predictions.

The project emits a prediction for every segment every seven days while each
label covers 30 days.  Adjacent prediction cycles therefore overlap and are
not independent.  Confidence intervals in this module resample consecutive
prediction cycles in blocks instead of treating millions of segment-window
rows as independent observations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OperatingMetrics:
    threshold: float
    recall_combined: float
    recall_fatal: float
    recall_injury: float
    precision: float
    f1: float
    flag_rate: float
    support_total: int
    support_positive: int
    support_fatal: int
    support_injury: int
    feasible: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate_predictions(
    y_true: Iterable[int],
    y_score: Iterable[float],
    has_fatal: Iterable[int],
    has_injury: Iterable[int],
    threshold: float,
    *,
    precision_floor: float = 0.05,
    max_flag_rate: float = 0.30,
    fatal_recall_floor: float = 0.50,
) -> OperatingMetrics:
    """Evaluate a score threshold against every locked operating constraint."""
    y = np.asarray(y_true, dtype=np.int8)
    score = np.asarray(y_score, dtype=float)
    fatal = np.asarray(has_fatal, dtype=bool)
    injury_only = np.asarray(has_injury, dtype=bool) & ~fatal

    if not (len(y) == len(score) == len(fatal) == len(injury_only)):
        raise ValueError("All evaluation arrays must have equal length")
    if len(y) == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    if not np.isfinite(score).all():
        raise ValueError("y_score contains NaN or infinite values")

    predicted = score >= threshold
    tp = int(np.count_nonzero(predicted & (y == 1)))
    flagged = int(predicted.sum())
    positives = int(y.sum())
    fatal_caught = int(np.count_nonzero(predicted & fatal))
    injury_caught = int(np.count_nonzero(predicted & injury_only))

    recall = _safe_ratio(tp, positives)
    precision = _safe_ratio(tp, flagged)
    fatal_recall = _safe_ratio(fatal_caught, fatal.sum())
    injury_recall = _safe_ratio(injury_caught, injury_only.sum())
    flag_rate = _safe_ratio(flagged, len(y))
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    feasible = (
        precision >= precision_floor
        and flag_rate <= max_flag_rate
        and fatal_recall >= fatal_recall_floor
    )

    return OperatingMetrics(
        threshold=float(threshold),
        recall_combined=recall,
        recall_fatal=fatal_recall,
        recall_injury=injury_recall,
        precision=precision,
        f1=f1,
        flag_rate=flag_rate,
        support_total=len(y),
        support_positive=positives,
        support_fatal=int(fatal.sum()),
        support_injury=int(injury_only.sum()),
        feasible=feasible,
    )


def find_best_operating_point(
    y_true: Iterable[int],
    y_score: Iterable[float],
    has_fatal: Iterable[int],
    has_injury: Iterable[int],
    *,
    precision_floor: float = 0.05,
    max_flag_rate: float = 0.30,
    fatal_recall_floor: float = 0.50,
) -> OperatingMetrics | None:
    """Find the exact feasible cutoff with maximum fatal recall.

    Candidates are evaluated at every distinct score boundary up to the
    maximum allowed flag count. Tied scores are kept together so the reported
    threshold can be reproduced with ``score >= threshold``.
    """
    y = np.asarray(y_true, dtype=np.int8)
    score = np.asarray(y_score, dtype=float)
    fatal = np.asarray(has_fatal, dtype=np.int8)
    injury_only = np.asarray(has_injury, dtype=bool) & ~fatal.astype(bool)
    injury_only = injury_only.astype(np.int8)

    if not (len(y) == len(score) == len(fatal) == len(injury_only)):
        raise ValueError("All evaluation arrays must have equal length")
    if len(y) == 0:
        raise ValueError("Cannot search an empty dataset")
    if not np.isfinite(score).all():
        raise ValueError("y_score contains NaN or infinite values")

    order = np.argsort(-score, kind="mergesort")
    sorted_score = score[order]
    sorted_y = y[order]
    sorted_fatal = fatal[order]
    cumulative_tp = np.cumsum(sorted_y)
    cumulative_fatal = np.cumsum(sorted_fatal)

    max_flags = int(np.floor(max_flag_rate * len(y)))
    if max_flags < 1:
        return None

    boundary = np.flatnonzero(np.r_[sorted_score[1:] != sorted_score[:-1], True])
    boundary = boundary[boundary < max_flags]
    if not len(boundary):
        return None

    flagged = boundary + 1
    recall = cumulative_tp[boundary] / max(int(y.sum()), 1)
    precision = cumulative_tp[boundary] / flagged
    fatal_recall = cumulative_fatal[boundary] / max(int(fatal.sum()), 1)
    flag_rate = flagged / len(y)
    feasible = (
        (precision >= precision_floor)
        & (fatal_recall >= fatal_recall_floor)
        & (flag_rate <= max_flag_rate)
    )
    candidate_positions = np.flatnonzero(feasible)
    if not len(candidate_positions):
        return None

    # Fatal recall is primary; combined recall, precision, then lower flag rate
    # resolve ties deterministically.
    best = max(
        candidate_positions,
        key=lambda i: (fatal_recall[i], recall[i], precision[i], -flag_rate[i]),
    )
    threshold = float(sorted_score[boundary[best]])
    return evaluate_predictions(
        y,
        score,
        fatal,
        injury_only,
        threshold,
        precision_floor=precision_floor,
        max_flag_rate=max_flag_rate,
        fatal_recall_floor=fatal_recall_floor,
    )


def moving_block_bootstrap_ci(
    frame: pd.DataFrame,
    *,
    threshold: float,
    n_resamples: int = 1_000,
    block_length: int = 5,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Return percentile CIs by resampling consecutive prediction cycles.

    Required columns are ``window_start``, ``label``, ``score``, ``has_fatal``
    and ``has_injury``. A five-cycle block corresponds to 35 days at the
    project's seven-day step and preserves dependence induced by 30-day labels.
    """
    required = {"window_start", "label", "score", "has_fatal", "has_injury"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if n_resamples < 1 or block_length < 1:
        raise ValueError("n_resamples and block_length must be positive")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    work = frame[list(required)].copy()
    work["predicted"] = work["score"].to_numpy() >= threshold
    work["tp"] = work["predicted"] & work["label"].astype(bool)
    work["fatal"] = work["has_fatal"].astype(bool)
    work["fatal_caught"] = work["predicted"] & work["fatal"]
    work["injury_only"] = work["has_injury"].astype(bool) & ~work["fatal"]
    work["injury_caught"] = work["predicted"] & work["injury_only"]

    counts = (
        work.groupby("window_start", sort=True)
        .agg(
            total=("label", "size"),
            positive=("label", "sum"),
            flagged=("predicted", "sum"),
            tp=("tp", "sum"),
            fatal=("fatal", "sum"),
            fatal_caught=("fatal_caught", "sum"),
            injury=("injury_only", "sum"),
            injury_caught=("injury_caught", "sum"),
        )
        .to_numpy(dtype=float)
    )
    n_cycles = len(counts)
    if n_cycles < block_length:
        raise ValueError("Not enough prediction cycles for the requested block length")

    rng = np.random.default_rng(random_state)
    draws = np.empty((n_resamples, 5), dtype=float)
    blocks_needed = ceil(n_cycles / block_length)
    offsets = np.arange(block_length)

    for sample_id in range(n_resamples):
        starts = rng.integers(0, n_cycles, size=blocks_needed)
        indices = ((starts[:, None] + offsets) % n_cycles).ravel()[:n_cycles]
        total, positive, flagged, tp, fatal, fatal_caught, injury, injury_caught = (
            counts[indices].sum(axis=0)
        )
        recall = _safe_ratio(tp, positive)
        precision = _safe_ratio(tp, flagged)
        fatal_recall = _safe_ratio(fatal_caught, fatal)
        injury_recall = _safe_ratio(injury_caught, injury)
        flag_rate = _safe_ratio(flagged, total)
        draws[sample_id] = recall, fatal_recall, injury_recall, precision, flag_rate

    alpha = (1 - confidence_level) / 2
    names = ("recall_combined", "recall_fatal", "recall_injury", "precision", "flag_rate")
    return {
        name: {
            "lower": float(np.quantile(draws[:, i], alpha)),
            "median": float(np.quantile(draws[:, i], 0.5)),
            "upper": float(np.quantile(draws[:, i], 1 - alpha)),
        }
        for i, name in enumerate(names)
    }
