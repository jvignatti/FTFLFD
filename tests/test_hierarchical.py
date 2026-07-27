import pandas as pd

from src.features.hierarchical import compute_expanding_town_fatal_rate


def test_expanding_town_rate_excludes_current_and_future_events():
    crashes = pd.DataFrame(
        {
            "segment_id": ["A", "B", "A"],
            "town": ["X", "X", "X"],
            "event_date": pd.to_datetime(["2010-01-10", "2010-02-01", "2010-02-10"]),
            "severity_class": ["fatal", "fatal", "injury"],
        }
    )
    windows = pd.DataFrame(
        {
            "segment_id": ["A", "B", "A"],
            "window_start": pd.to_datetime(["2010-01-01", "2010-02-01", "2010-03-01"]),
        }
    )
    values = compute_expanding_town_fatal_rate(windows, crashes)
    assert values.tolist() == [0.0, 1.0, 2.0]
