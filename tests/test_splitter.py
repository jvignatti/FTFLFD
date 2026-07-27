import pandas as pd

from src.training.splitter import compute_boundaries


def test_compute_boundaries_applies_thirty_day_gap():
    config = {
        "gap_days": 30,
        "splits": {
            "train": {"start": "2010-01-01", "end": "2019-12-31"},
            "val": {"start": "2020-01-01", "end": "2021-12-31"},
        },
    }
    boundaries = compute_boundaries(config)
    assert boundaries["train"]["effective_start"] == pd.Timestamp("2010-01-01")
    assert boundaries["val"]["effective_start"] == pd.Timestamp("2020-01-30")
