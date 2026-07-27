import pandas as pd

from src.features.baseline_features import compute_expanding_segment_rates


def test_expanding_rates_never_use_current_or_future_crashes():
    crashes = pd.DataFrame(
        {
            "segment_id": ["A", "A", "A"],
            "event_date": pd.to_datetime(["2010-01-10", "2010-02-01", "2010-02-10"]),
            "severity_class": ["fatal", "pdo", "injury"],
        }
    )
    windows = pd.DataFrame(
        {
            "segment_id": ["A", "A", "A", "B"],
            "window_start": pd.to_datetime(
                ["2010-01-01", "2010-02-01", "2010-03-01", "2010-03-01"]
            ),
        }
    )

    rates = compute_expanding_segment_rates(windows, crashes)

    assert rates.loc[0, "segment_crash_rate"] == 0
    # The PDO crash exactly on 2010-02-01 is not available at prediction time.
    assert rates.loc[1, "segment_crash_rate"] == 1
    assert rates.loc[1, "segment_fatal_rate"] == 1
    assert rates.loc[2, "segment_crash_rate"] == 3
    assert rates.loc[2, "segment_injury_rate"] == 1
    assert (rates.loc[3] == 0).all()
