"""
baseline_features.py — Computes features for the baseline model (Iteration 001).

Features are intentionally simple. The baseline validates the pipeline,
not the model. If this does not beat random chance, the problem is in
the data or framing, not in the model.

All features are computed from TRAINING DATA ONLY and applied forward
to val/benchmark sets. No leakage by construction.

Feature list (8 features):
  1. segment_crash_rate     — historical crashes per year in this segment
  2. segment_fatal_rate     — historical fatal crashes per year in this segment
  3. segment_injury_rate    — historical injury crashes per year in this segment
  4. segment_pdo_rate       — historical PDO crashes per year in this segment
  5. month                  — month of year from window_start (1-12)
  6. is_winter              — November through March (Vermont winter)
  7. is_weekend_heavy       — June through October (tourism/weekend traffic)
  8. segment_type_is_grid   — 1 if grid cell, 0 if LRS segment
"""

import calendar

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"


def compute_segment_rates(train_crashes: pd.DataFrame) -> pd.DataFrame:
    """Compute per-segment historical rates from training crash data.

    These rates are computed ONCE from training data and applied to all splits.
    This is the canonical method to prevent leakage — rates never see
    validation or benchmark data.

    Args:
        train_crashes: Crash-level training DataFrame with segment_id,
                       severity_class, event_date

    Returns:
        DataFrame with one row per segment_id and rate columns.
    """
    df = train_crashes[train_crashes["segment_id"].notna()].copy()

    if len(df) == 0:
        raise ValueError("No rows with valid segment_id in training data")

    # Compute years spanned by training data
    min_date = df["event_date"].min()
    max_date = df["event_date"].max()
    years_spanned = max((max_date - min_date).days / 365.25, 1.0)

    print(f"  Training period: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
    print(f"  Years spanned: {years_spanned:.2f}")

    # Count by segment and severity
    counts = df.groupby("segment_id").agg(
        total_crashes=("OBJECTID", "count"),
        fatal_crashes=("severity_class", lambda x: (x == "fatal").sum()),
        injury_crashes=("severity_class", lambda x: (x == "injury").sum()),
        pdo_crashes=("severity_class", lambda x: (x == "pdo").sum()),
        segment_type=("segment_type", "first"),
    ).reset_index()

    # Compute annual rates
    counts["segment_crash_rate"] = counts["total_crashes"] / years_spanned
    counts["segment_fatal_rate"] = counts["fatal_crashes"] / years_spanned
    counts["segment_injury_rate"] = counts["injury_crashes"] / years_spanned
    counts["segment_pdo_rate"] = counts["pdo_crashes"] / years_spanned

    # Keep only rate columns and segment_type
    rates = counts[[
        "segment_id", "segment_type",
        "segment_crash_rate", "segment_fatal_rate",
        "segment_injury_rate", "segment_pdo_rate"
    ]]

    print(f"  Computed rates for {len(rates):,} segments")
    return rates


def add_calendar_features(windows: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features derived from window_start date."""
    df = windows.copy()
    df["month"] = df["window_start"].dt.month
    df["is_winter"] = df["month"].isin([11, 12, 1, 2, 3]).astype(int)
    df["is_weekend_heavy"] = df["month"].isin([6, 7, 8, 9, 10]).astype(int)
    return df


def add_extended_calendar_features(windows: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic seasonal-cycle and major travel-holiday exposure."""
    df = windows.copy()
    start = pd.to_datetime(df["window_start"])
    day = start.dt.dayofyear
    angle = 2 * np.pi * day / 365.25
    df["day_of_year_sin"] = np.sin(angle)
    df["day_of_year_cos"] = np.cos(angle)
    df["iso_week"] = start.dt.isocalendar().week.astype(int)
    holidays: list[pd.Timestamp] = []
    for year in range(int(start.dt.year.min()), int(start.dt.year.max()) + 2):
        may_mondays = [
            week[calendar.MONDAY]
            for week in calendar.monthcalendar(year, 5)
            if week[calendar.MONDAY]
        ]
        november_thursdays = [
            week[calendar.THURSDAY]
            for week in calendar.monthcalendar(year, 11)
            if week[calendar.THURSDAY]
        ]
        holidays.extend(
            [
                pd.Timestamp(year, 1, 1),
                pd.Timestamp(year, 7, 4),
                pd.Timestamp(year, 12, 25),
                pd.Timestamp(year, 5, may_mondays[-1]),
                pd.Timestamp(year, 9, 1)
                + pd.offsets.WeekOfMonth(week=0, weekday=calendar.MONDAY),
                pd.Timestamp(year, 11, november_thursdays[3]),
            ]
        )
    starts = start.to_numpy(dtype="datetime64[ns]")
    ends = starts + np.timedelta64(30, "D")
    overlap = np.zeros(len(df), dtype=np.int8)
    for holiday in holidays:
        date = holiday.to_datetime64()
        overlap |= ((starts <= date) & (date < ends)).astype(np.int8)
    df["contains_major_travel_holiday"] = overlap
    return df


def build_baseline_features(
    windows: pd.DataFrame,
    segment_rates: pd.DataFrame
) -> pd.DataFrame:
    """Join segment rates to window observations and add calendar features.

    Args:
        windows: Window-level observations (from window_generator)
        segment_rates: Per-segment rates (from compute_segment_rates)

    Returns:
        DataFrame ready for model training with feature columns and label.
    """
    df = windows.copy()

    # Join segment rates
    df = df.merge(segment_rates, on="segment_id", how="left", suffixes=("", "_rate"))

    # Handle segments that exist in val/bench but not in training
    # (new segments — no historical rate available)
    rate_cols = [
        "segment_crash_rate", "segment_fatal_rate",
        "segment_injury_rate", "segment_pdo_rate"
    ]
    new_segments = df[rate_cols[0]].isna().sum()
    if new_segments > 0:
        print(f"  {new_segments:,} observations from segments not seen in training (rates set to 0)")
        for col in rate_cols:
            df[col] = df[col].fillna(0.0)

    # Add calendar features
    df = add_calendar_features(df)

    # Binary encode segment type
    # Use segment_type from rates if available, fall back to windows
    if "segment_type_rate" in df.columns:
        df["segment_type"] = df["segment_type_rate"].fillna(df["segment_type"])
        df = df.drop(columns=["segment_type_rate"])
    df["segment_type_is_grid"] = (df["segment_type"] == "grid").astype(int)

    return df


FEATURE_COLUMNS = [
    "segment_crash_rate",
    "segment_fatal_rate",
    "segment_injury_rate",
    "segment_pdo_rate",
    "month",
    "is_winter",
    "is_weekend_heavy",
    "segment_type_is_grid",
]


def compute_expanding_segment_rates(
    windows: pd.DataFrame,
    historical_crashes: pd.DataFrame,
) -> pd.DataFrame:
    """Compute leakage-safe segment rates available at each window start.

    Unlike :func:`compute_segment_rates`, this function is suitable for rows
    inside the training period. Each row uses only crashes whose event date is
    strictly earlier than that row's ``window_start``. Rates are annualized by
    elapsed history, with a one-year minimum denominator to avoid unstable
    extrapolation during the first year.
    """
    required_windows = {"segment_id", "window_start"}
    required_crashes = {"segment_id", "event_date", "severity_class"}
    if missing := required_windows - set(windows.columns):
        raise ValueError(f"Windows missing required columns: {sorted(missing)}")
    if missing := required_crashes - set(historical_crashes.columns):
        raise ValueError(f"Crashes missing required columns: {sorted(missing)}")

    work_windows = windows[["segment_id", "window_start"]].reset_index(drop=True).copy()
    work_windows["window_start"] = pd.to_datetime(work_windows["window_start"])
    crashes = historical_crashes.dropna(subset=["segment_id", "event_date"]).copy()
    crashes["event_date"] = pd.to_datetime(crashes["event_date"])
    crashes = crashes.sort_values(["segment_id", "event_date"], kind="mergesort")

    rate_columns = [
        "segment_crash_rate",
        "segment_fatal_rate",
        "segment_injury_rate",
        "segment_pdo_rate",
    ]
    values = np.zeros((len(work_windows), len(rate_columns)), dtype=np.float64)
    if crashes.empty:
        return pd.DataFrame(values, columns=rate_columns, index=windows.index)

    history_start = crashes["event_date"].min()
    crash_groups = {key: group for key, group in crashes.groupby("segment_id", sort=False)}

    for segment_id, positions in work_windows.groupby("segment_id", sort=False).indices.items():
        window_group = work_windows.iloc[positions]
        crash_group = crash_groups.get(segment_id)
        if crash_group is None:
            continue

        event_ns = crash_group["event_date"].to_numpy(dtype="datetime64[ns]").astype("int64")
        window_ns = (
            window_group["window_start"].to_numpy(dtype="datetime64[ns]").astype("int64")
        )
        # side="left" excludes crashes exactly at prediction time.
        cutoffs = np.searchsorted(event_ns, window_ns, side="left")
        severity = crash_group["severity_class"].to_numpy()
        cumulative = np.column_stack(
            [
                np.arange(1, len(crash_group) + 1),
                np.cumsum(severity == "fatal"),
                np.cumsum(severity == "injury"),
                np.cumsum(severity == "pdo"),
            ]
        )
        cumulative = np.vstack([np.zeros(4, dtype=np.int64), cumulative])
        counts = cumulative[cutoffs]
        elapsed_years = np.maximum(
            (window_group["window_start"] - history_start).dt.total_seconds().to_numpy()
            / (365.25 * 24 * 60 * 60),
            1.0,
        )
        values[positions] = counts / elapsed_years[:, None]

    return pd.DataFrame(values, columns=rate_columns, index=windows.index)


def compute_rolling_segment_counts(
    windows: pd.DataFrame,
    historical_crashes: pd.DataFrame,
    lookback_days: tuple[int, ...] = (30, 90, 365),
) -> pd.DataFrame:
    """Count strictly prior crashes in fixed rolling lookback periods."""
    required_windows = {"segment_id", "window_start"}
    required_crashes = {"segment_id", "event_date", "severity_class"}
    if missing := required_windows - set(windows.columns):
        raise ValueError(f"Windows missing required columns: {sorted(missing)}")
    if missing := required_crashes - set(historical_crashes.columns):
        raise ValueError(f"Crashes missing required columns: {sorted(missing)}")
    if not lookback_days or any(days <= 0 for days in lookback_days):
        raise ValueError("lookback_days must contain positive integers")

    work = windows[["segment_id", "window_start"]].reset_index(drop=True).copy()
    work["window_start"] = pd.to_datetime(work["window_start"])
    crashes = historical_crashes.dropna(subset=["segment_id", "event_date"]).copy()
    crashes["event_date"] = pd.to_datetime(crashes["event_date"])
    crashes = crashes.sort_values(["segment_id", "event_date"], kind="mergesort")
    severities = ("all", "fatal", "injury", "pdo")
    columns = [
        f"recent_{days}d_{severity}_count"
        for days in lookback_days
        for severity in severities
    ]
    values = np.zeros((len(work), len(columns)), dtype=np.int16)
    crash_groups = {
        key: group for key, group in crashes.groupby("segment_id", sort=False)
    }

    for segment_id, positions in work.groupby("segment_id", sort=False).indices.items():
        group = crash_groups.get(segment_id)
        if group is None:
            continue
        event_ns = group["event_date"].to_numpy(dtype="datetime64[ns]").astype("int64")
        window_ns = (
            work.iloc[positions]["window_start"]
            .to_numpy(dtype="datetime64[ns]")
            .astype("int64")
        )
        severity = group["severity_class"].to_numpy()
        cumulative = {
            "all": np.arange(1, len(group) + 1),
            "fatal": np.cumsum(severity == "fatal"),
            "injury": np.cumsum(severity == "injury"),
            "pdo": np.cumsum(severity == "pdo"),
        }
        right = np.searchsorted(event_ns, window_ns, side="left")
        column_index = 0
        for days in lookback_days:
            lower_ns = window_ns - pd.Timedelta(days=days).value
            left = np.searchsorted(event_ns, lower_ns, side="left")
            for name in severities:
                prefix = np.r_[0, cumulative[name]]
                values[positions, column_index] = prefix[right] - prefix[left]
                column_index += 1
    return pd.DataFrame(values, columns=columns, index=windows.index)


CRASH_PROFILE_COLUMNS = [
    "prior_night_fraction",
    "prior_impaired_fraction",
    "prior_headon_fraction",
    "prior_single_vehicle_fraction",
    "prior_vulnerable_user_fraction",
]


def compute_expanding_crash_profile(
    windows: pd.DataFrame,
    historical_crashes: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly-prior segment crash-context fractions.

    These attributes describe past crashes, not the future event being predicted.
    Fractions use no full-period prior or smoothing constant, so training rows cannot
    inherit information from crashes later than their prediction timestamp.
    """
    required_windows = {"segment_id", "window_start"}
    required_crashes = {
        "segment_id",
        "event_date",
        "DayNight",
        "Impairment",
        "DirOfCollision",
        "Involving",
    }
    if missing := required_windows - set(windows.columns):
        raise ValueError(f"Windows missing required columns: {sorted(missing)}")
    if missing := required_crashes - set(historical_crashes.columns):
        raise ValueError(f"Crashes missing required columns: {sorted(missing)}")

    work = windows[["segment_id", "window_start"]].reset_index(drop=True).copy()
    work["window_start"] = pd.to_datetime(work["window_start"])
    crashes = historical_crashes.dropna(subset=["segment_id", "event_date"]).copy()
    crashes["event_date"] = pd.to_datetime(crashes["event_date"])
    crashes = crashes.sort_values(["segment_id", "event_date"], kind="mergesort")
    values = np.zeros((len(work), len(CRASH_PROFILE_COLUMNS)), dtype=np.float32)
    crash_groups = {
        key: group for key, group in crashes.groupby("segment_id", sort=False)
    }

    for segment_id, positions in work.groupby("segment_id", sort=False).indices.items():
        group = crash_groups.get(segment_id)
        if group is None:
            continue
        event_ns = group["event_date"].to_numpy(dtype="datetime64[ns]").astype("int64")
        window_ns = (
            work.iloc[positions]["window_start"]
            .to_numpy(dtype="datetime64[ns]")
            .astype("int64")
        )
        cutoffs = np.searchsorted(event_ns, window_ns, side="left")
        collision = group["DirOfCollision"].fillna("").astype(str)
        involving = group["Involving"].fillna("").astype(str)
        indicators = np.column_stack(
            [
                group["DayNight"].eq("Night"),
                group["Impairment"].notna(),
                collision.eq("Head On"),
                collision.eq("Single Vehicle Crash"),
                involving.isin(["Motorcycle", "Pedestrian", "Bicycle"]),
            ]
        ).astype(np.int32)
        cumulative = np.vstack(
            [np.zeros((1, indicators.shape[1]), dtype=np.int32), indicators.cumsum(0)]
        )
        counts = cumulative[cutoffs]
        denominator = np.maximum(cutoffs, 1)[:, None]
        values[positions] = counts / denominator
    return pd.DataFrame(values, columns=CRASH_PROFILE_COLUMNS, index=windows.index)


def compute_expanding_spatial_kde(
    windows: pd.DataFrame,
    historical_crashes: pd.DataFrame,
    universe: pd.DataFrame,
    fatal_sigmas: tuple[float, ...] = (1.5, 3.0, 6.0),
    all_sigma: float = 3.0,
) -> pd.DataFrame:
    """Compute strictly-prior Gaussian crash densities on the fixed grid."""
    required_windows = {"segment_id", "window_start"}
    required_crashes = {"event_date", "severity_class", "grid_row", "grid_col"}
    required_universe = {"segment_id", "grid_row", "grid_col"}
    if missing := required_windows - set(windows.columns):
        raise ValueError(f"Windows missing KDE columns: {sorted(missing)}")
    if missing := required_crashes - set(historical_crashes.columns):
        raise ValueError(f"Crashes missing KDE columns: {sorted(missing)}")
    if missing := required_universe - set(universe.columns):
        raise ValueError(f"Universe missing KDE columns: {sorted(missing)}")
    if not fatal_sigmas or any(sigma <= 0 for sigma in fatal_sigmas) or all_sigma <= 0:
        raise ValueError("KDE bandwidths must be positive")

    min_row, max_row = int(universe.grid_row.min()), int(universe.grid_row.max())
    min_col, max_col = int(universe.grid_col.min()), int(universe.grid_col.max())
    shape = (max_row - min_row + 1, max_col - min_col + 1)
    lookup = universe.set_index("segment_id")[["grid_row", "grid_col"]]
    window_rows = windows["segment_id"].map(lookup["grid_row"]).to_numpy() - min_row
    window_cols = windows["segment_id"].map(lookup["grid_col"]).to_numpy() - min_col
    starts = pd.to_datetime(windows["window_start"])
    columns = [f"fatal_kde_sigma_{sigma:g}" for sigma in fatal_sigmas]
    columns.append(f"all_kde_sigma_{all_sigma:g}")
    values = np.zeros((len(windows), len(columns)), dtype=np.float32)

    crashes = historical_crashes.dropna(
        subset=["event_date", "grid_row", "grid_col"]
    ).copy()
    crashes["event_date"] = pd.to_datetime(crashes["event_date"])
    crashes = crashes.sort_values("event_date", kind="mergesort")
    event_ns = crashes["event_date"].to_numpy(dtype="datetime64[ns]").astype("int64")
    crash_rows = crashes["grid_row"].astype(int).to_numpy() - min_row
    crash_cols = crashes["grid_col"].astype(int).to_numpy() - min_col
    crash_fatal = crashes["severity_class"].eq("fatal").to_numpy()
    all_counts = np.zeros(shape, dtype=np.float32)
    fatal_counts = np.zeros(shape, dtype=np.float32)
    pointer = 0
    cached_pointer = -1
    cached_surfaces: list[np.ndarray] = []
    for start, positions in starts.groupby(starts, sort=True).groups.items():
        cutoff = np.searchsorted(event_ns, pd.Timestamp(start).value, side="left")
        if cutoff > pointer:
            np.add.at(all_counts, (crash_rows[pointer:cutoff], crash_cols[pointer:cutoff]), 1)
            fatal_slice = np.flatnonzero(crash_fatal[pointer:cutoff]) + pointer
            np.add.at(fatal_counts, (crash_rows[fatal_slice], crash_cols[fatal_slice]), 1)
            pointer = cutoff
        if pointer != cached_pointer:
            cached_surfaces = [
                gaussian_filter(fatal_counts, sigma=sigma, mode="constant")
                for sigma in fatal_sigmas
            ]
            cached_surfaces.append(
                gaussian_filter(all_counts, sigma=all_sigma, mode="constant")
            )
            cached_pointer = pointer
        pos = np.asarray(list(positions), dtype=np.int64)
        for column_index, surface in enumerate(cached_surfaces):
            values[pos, column_index] = surface[
                window_rows[pos].astype(int), window_cols[pos].astype(int)
            ]
    return pd.DataFrame(values, columns=columns, index=windows.index)


def prepare_xy(df: pd.DataFrame):
    """Extract feature matrix X and label vector y."""
    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].copy()

    # Final safety check — no NaN in features
    nan_counts = X.isna().sum()
    if nan_counts.any():
        print(f"  WARNING: NaN in features:\n{nan_counts[nan_counts > 0]}")
        X = X.fillna(0.0)

    return X, y


if __name__ == "__main__":
    # Load training crashes for rate computation
    train_crashes = pd.read_parquet(SPLITS_DIR / "train.parquet")

    print("Computing segment rates from training data...")
    segment_rates = compute_segment_rates(train_crashes)

    # Load window observations
    for split_name in ["train", "val", "b1", "b2", "b3", "b4"]:
        windows_path = SPLITS_DIR / f"{split_name}_windows.parquet"
        if not windows_path.exists():
            print(f"  SKIP: {windows_path.name} not found")
            continue

        print(f"\nBuilding features for {split_name}...")
        windows = pd.read_parquet(windows_path)
        featured = build_baseline_features(windows, segment_rates)
        X, y = prepare_xy(featured)

        print(f"  Shape: X={X.shape}, y={y.shape}")
        print(f"  Positive rate: {y.mean():.4f}")
        print(f"  Features: {list(X.columns)}")

        # Save featured dataset
        output_path = SPLITS_DIR / f"{split_name}_featured.parquet"
        featured.to_parquet(output_path, index=False)
        print(f"  Saved: {output_path.name}")

    print("\nDone.")
