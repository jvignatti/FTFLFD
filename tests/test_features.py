import pandas as pd

from src.features.baseline_features import (
    compute_expanding_crash_profile,
    compute_expanding_segment_rates,
    compute_expanding_spatial_kde,
    compute_rolling_segment_counts,
)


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


def test_rolling_counts_use_only_events_before_each_window():
    crashes = pd.DataFrame(
        {
            "segment_id": ["A", "A", "A"],
            "event_date": pd.to_datetime(["2020-01-01", "2020-03-01", "2020-04-01"]),
            "severity_class": ["fatal", "injury", "pdo"],
        }
    )
    windows = pd.DataFrame(
        {
            "segment_id": ["A", "A"],
            "window_start": pd.to_datetime(["2020-03-01", "2020-04-01"]),
        }
    )
    counts = compute_rolling_segment_counts(windows, crashes, (30, 90))
    assert counts.loc[0, "recent_30d_all_count"] == 0
    assert counts.loc[0, "recent_90d_fatal_count"] == 1
    assert counts.loc[1, "recent_90d_all_count"] == 1
    assert counts.loc[1, "recent_90d_injury_count"] == 1
    assert counts.loc[1, "recent_90d_pdo_count"] == 0


def test_crash_profile_excludes_current_and_future_context():
    crashes = pd.DataFrame(
        {
            "segment_id": ["A", "A", "A"],
            "event_date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
            "DayNight": ["Night", "Day", "Night"],
            "Impairment": ["Alcohol", None, "Drugs"],
            "DirOfCollision": ["Head On", "Single Vehicle Crash", "Head On"],
            "Involving": ["Motorcycle", None, "Pedestrian"],
        }
    )
    windows = pd.DataFrame(
        {
            "segment_id": ["A", "A", "B"],
            "window_start": pd.to_datetime(["2020-02-01", "2020-03-01", "2020-04-01"]),
        }
    )
    profile = compute_expanding_crash_profile(windows, crashes)
    assert profile.loc[0, "prior_night_fraction"] == 1
    assert profile.loc[0, "prior_single_vehicle_fraction"] == 0
    assert profile.loc[1, "prior_night_fraction"] == 0.5
    assert profile.loc[1, "prior_single_vehicle_fraction"] == 0.5
    assert profile.loc[1, "prior_vulnerable_user_fraction"] == 0.5
    assert (profile.loc[2] == 0).all()


def test_spatial_kde_excludes_crash_at_prediction_time():
    universe = pd.DataFrame(
        {
            "segment_id": ["A", "B"],
            "grid_row": [0, 0],
            "grid_col": [0, 1],
        }
    )
    crashes = pd.DataFrame(
        {
            "event_date": pd.to_datetime(["2020-02-01"]),
            "severity_class": ["fatal"],
            "grid_row": [0],
            "grid_col": [0],
        }
    )
    windows = pd.DataFrame(
        {
            "segment_id": ["A", "A", "B"],
            "window_start": pd.to_datetime(
                ["2020-02-01", "2020-02-02", "2020-02-02"]
            ),
        }
    )
    density = compute_expanding_spatial_kde(
        windows, crashes, universe, fatal_sigmas=(1.0,), all_sigma=1.0
    )
    assert density.loc[0, "fatal_kde_sigma_1"] == 0
    assert density.loc[1, "fatal_kde_sigma_1"] > density.loc[2, "fatal_kde_sigma_1"] > 0
