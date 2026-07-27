"""Leakage-safe hierarchical geographic features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def segment_town_mapping(crashes: pd.DataFrame) -> pd.Series:
    """Return the deterministic modal town for each prediction segment."""
    valid = crashes.dropna(subset=["segment_id", "town"])
    return valid.groupby("segment_id")["town"].agg(lambda values: values.mode().iloc[0])


def compute_expanding_town_fatal_rate(
    windows: pd.DataFrame,
    historical_crashes: pd.DataFrame,
    mapping: pd.Series | None = None,
) -> pd.Series:
    """Annualized town fatalities known strictly before each window start."""
    required_windows = {"segment_id", "window_start"}
    required_crashes = {"town", "event_date", "severity_class", "segment_id"}
    if missing := required_windows - set(windows.columns):
        raise ValueError(f"Windows missing required columns: {sorted(missing)}")
    if missing := required_crashes - set(historical_crashes.columns):
        raise ValueError(f"Crashes missing required columns: {sorted(missing)}")

    mapping = segment_town_mapping(historical_crashes) if mapping is None else mapping
    work = windows[["segment_id", "window_start"]].reset_index(drop=True).copy()
    work["window_start"] = pd.to_datetime(work["window_start"])
    work["town"] = work["segment_id"].map(mapping)
    crashes = historical_crashes.dropna(subset=["town", "event_date"]).copy()
    crashes["event_date"] = pd.to_datetime(crashes["event_date"])
    crashes = crashes.sort_values(["town", "event_date"], kind="mergesort")
    history_start = crashes["event_date"].min()
    values = np.zeros(len(work), dtype=float)
    crash_groups = {key: group for key, group in crashes.groupby("town", sort=False)}

    for town, labels in work.dropna(subset=["town"]).groupby("town", sort=False).groups.items():
        positions = np.asarray(labels, dtype=int)
        town_crashes = crash_groups.get(town)
        if town_crashes is None:
            continue
        window_group = work.iloc[positions]
        event_ns = town_crashes["event_date"].to_numpy(dtype="datetime64[ns]").astype("int64")
        window_ns = (
            window_group["window_start"].to_numpy(dtype="datetime64[ns]").astype("int64")
        )
        cutoffs = np.searchsorted(event_ns, window_ns, side="left")
        cumulative_fatal = np.r_[
            0, np.cumsum(town_crashes["severity_class"].eq("fatal").to_numpy())
        ]
        elapsed_years = np.maximum(
            (window_group["window_start"] - history_start).dt.total_seconds().to_numpy()
            / (365.25 * 24 * 60 * 60),
            1.0,
        )
        values[positions] = cumulative_fatal[cutoffs] / elapsed_years
    return pd.Series(values, index=windows.index, name="town_fatal_rate")


def compute_static_town_fatal_rate(historical_crashes: pd.DataFrame) -> pd.Series:
    """Annualized town fatal rate for forward application after training."""
    crashes = historical_crashes.dropna(subset=["town", "event_date"])
    years = max(
        (crashes["event_date"].max() - crashes["event_date"].min()).days / 365.25,
        1.0,
    )
    return crashes.groupby("town")["severity_class"].apply(lambda x: x.eq("fatal").sum()) / years
