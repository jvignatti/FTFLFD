import numpy as np
import pandas as pd

from src.evaluation.constrained import (
    evaluate_predictions,
    find_best_operating_point,
    moving_block_bootstrap_ci,
)


def test_evaluate_predictions_enforces_all_constraints():
    metrics = evaluate_predictions(
        y_true=[1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        y_score=[0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        has_fatal=[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        has_injury=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        threshold=0.8,
        precision_floor=0.5,
        max_flag_rate=0.2,
        fatal_recall_floor=1.0,
    )

    assert metrics.feasible
    assert metrics.recall_combined == 1.0
    assert metrics.recall_fatal == 1.0
    assert metrics.recall_injury == 1.0
    assert metrics.precision == 1.0
    assert metrics.flag_rate == 0.2


def test_find_best_operating_point_uses_exact_score_boundary():
    result = find_best_operating_point(
        y_true=[1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        y_score=[0.91, 0.83, 0.79, 0.78, 0.2, 0.1, 0.09, 0.08, 0.07, 0.06],
        has_fatal=[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        has_injury=[0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        precision_floor=0.5,
        max_flag_rate=0.3,
        fatal_recall_floor=1.0,
    )

    assert result is not None
    assert result.threshold == 0.79
    assert result.flag_rate == 0.3
    assert result.recall_combined == 1.0


def test_find_best_operating_point_returns_none_when_constraints_conflict():
    result = find_best_operating_point(
        y_true=[0, 0, 0, 1],
        y_score=[0.9, 0.8, 0.7, 0.1],
        has_fatal=[0, 0, 0, 1],
        has_injury=[0, 0, 0, 0],
        precision_floor=0.5,
        max_flag_rate=0.5,
        fatal_recall_floor=1.0,
    )
    assert result is None


def test_moving_block_bootstrap_is_deterministic_and_ordered():
    rows = []
    for cycle in pd.date_range("2020-01-01", periods=10, freq="7D"):
        rows.extend(
            [
                (cycle, 1, 0.9, 1, 0),
                (cycle, 1, 0.8, 0, 1),
                (cycle, 0, 0.2, 0, 0),
                (cycle, 0, 0.1, 0, 0),
            ]
        )
    frame = pd.DataFrame(
        rows, columns=["window_start", "label", "score", "has_fatal", "has_injury"]
    )

    first = moving_block_bootstrap_ci(
        frame, threshold=0.5, n_resamples=50, block_length=5, random_state=42
    )
    second = moving_block_bootstrap_ci(
        frame, threshold=0.5, n_resamples=50, block_length=5, random_state=42
    )

    assert first == second
    for interval in first.values():
        assert interval["lower"] <= interval["median"] <= interval["upper"]
        assert np.isfinite(list(interval.values())).all()
