"""Outcome-independent road-grid prediction universe.

The historical window generator derives its segment universe from crashes inside
each split.  That makes future crash occurrence determine which negative rows
exist.  This module instead derives a fixed universe from road geometry and
uses the same universe for every split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

from src.ingestion.loader import (
    GRID_CELL_LAT,
    GRID_CELL_LON,
    GRID_ORIGIN_LAT,
    GRID_ORIGIN_LON,
)


def grid_segment_id(row: int, col: int) -> str:
    """Return the canonical road-grid identifier."""
    return f"GRID_{int(row)}_{int(col)}"


def build_road_grid_universe(roads: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return every fixed grid cell intersected by at least one road geometry."""
    if roads.crs is None:
        raise ValueError("Road geometries require a declared CRS")

    work = roads.loc[roads.geometry.notna() & ~roads.geometry.is_empty, ["geometry"]]
    if work.empty:
        raise ValueError("No valid road geometries")
    work = work.to_crs(4326)

    min_lon, min_lat, max_lon, max_lat = work.total_bounds
    min_row = max(0, int(np.floor((min_lat - GRID_ORIGIN_LAT) / GRID_CELL_LAT)))
    max_row = int(np.floor((max_lat - GRID_ORIGIN_LAT) / GRID_CELL_LAT))
    min_col = max(0, int(np.floor((min_lon - GRID_ORIGIN_LON) / GRID_CELL_LON)))
    max_col = int(np.floor((max_lon - GRID_ORIGIN_LON) / GRID_CELL_LON))

    records: list[tuple[int, int, object]] = []
    for row in range(min_row, max_row + 1):
        south = GRID_ORIGIN_LAT + row * GRID_CELL_LAT
        north = south + GRID_CELL_LAT
        for col in range(min_col, max_col + 1):
            west = GRID_ORIGIN_LON + col * GRID_CELL_LON
            east = west + GRID_CELL_LON
            records.append((row, col, box(west, south, east, north)))

    grid = gpd.GeoDataFrame(
        records, columns=["grid_row", "grid_col", "geometry"], crs=4326
    )
    intersected = gpd.sjoin(
        grid, work, how="inner", predicate="intersects"
    ).index.unique()
    result = grid.loc[intersected, ["grid_row", "grid_col"]].copy()
    result["segment_id"] = [
        grid_segment_id(row, col)
        for row, col in zip(result["grid_row"], result["grid_col"], strict=True)
    ]
    result["segment_type"] = "road_grid"
    return result.sort_values(["grid_row", "grid_col"]).reset_index(drop=True)


def assign_road_grid_segments(
    crashes: pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Assign crashes to the fixed road grid; unmatched rows receive no segment."""
    required = {"latitude", "longitude"}
    missing = required.difference(crashes.columns)
    if missing:
        raise ValueError(f"Missing crash columns: {sorted(missing)}")

    work = crashes.copy()
    valid = (
        work["latitude"].between(42.7, 45.1)
        & work["longitude"].between(-73.5, -71.4)
    )
    work["grid_row"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    work["grid_col"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    work.loc[valid, "grid_row"] = np.floor(
        (work.loc[valid, "latitude"] - GRID_ORIGIN_LAT) / GRID_CELL_LAT
    ).astype(int)
    work.loc[valid, "grid_col"] = np.floor(
        (work.loc[valid, "longitude"] - GRID_ORIGIN_LON) / GRID_CELL_LON
    ).astype(int)

    lookup = universe[["grid_row", "grid_col", "segment_id"]].drop_duplicates()
    work = work.drop(columns=["segment_id", "segment_type"], errors="ignore").merge(
        lookup, on=["grid_row", "grid_col"], how="left", validate="many_to_one"
    )
    work["segment_type"] = np.where(
        work["segment_id"].notna(), "road_grid", "none"
    )
    return work


def expand_crashes_to_neighbor_segments(
    crashes: pd.DataFrame,
    universe: pd.DataFrame,
    radius: int = 1,
) -> pd.DataFrame:
    """Map each crash to road cells within a Chebyshev neighborhood.

    The returned ``segment_id`` is the receiving cell, allowing the existing
    expanding-rate implementation to calculate leakage-safe neighborhood
    histories without special temporal logic.
    """
    if radius < 0:
        raise ValueError("radius must be non-negative")
    required = {"grid_row", "grid_col", "event_date", "severity_class"}
    missing = required.difference(crashes.columns)
    if missing:
        raise ValueError(f"Missing crash columns: {sorted(missing)}")

    events = crashes.dropna(subset=["grid_row", "grid_col"]).copy()
    if "OBJECTID" not in events:
        events["OBJECTID"] = np.arange(len(events))
    lookup = universe[["grid_row", "grid_col", "segment_id"]].rename(
        columns={
            "grid_row": "target_grid_row",
            "grid_col": "target_grid_col",
            "segment_id": "target_segment_id",
        }
    )
    parts = []
    for row_offset in range(-radius, radius + 1):
        for col_offset in range(-radius, radius + 1):
            part = events.copy()
            part["target_grid_row"] = part["grid_row"].astype(int) + row_offset
            part["target_grid_col"] = part["grid_col"].astype(int) + col_offset
            part = part.merge(
                lookup,
                on=["target_grid_row", "target_grid_col"],
                how="inner",
                validate="many_to_one",
            )
            part["segment_id"] = part["target_segment_id"]
            part["segment_type"] = "road_grid"
            parts.append(
                part[
                    [
                        "OBJECTID",
                        "segment_id",
                        "segment_type",
                        "event_date",
                        "severity_class",
                    ]
                ]
            )
    return pd.concat(parts, ignore_index=True)


def generate_universe_windows(
    crashes: pd.DataFrame,
    universe: pd.DataFrame,
    split_start: pd.Timestamp,
    split_end: pd.Timestamp,
    window_days: int = 30,
    step_days: int = 7,
) -> pd.DataFrame:
    """Generate labels for a fixed universe without outcome-based row selection."""
    required = {"event_date", "segment_id", "severity_class"}
    missing = required.difference(crashes.columns)
    if missing:
        raise ValueError(f"Missing crash columns: {sorted(missing)}")
    if universe["segment_id"].duplicated().any():
        raise ValueError("Universe segment_id values must be unique")

    starts = pd.date_range(
        pd.Timestamp(split_start),
        pd.Timestamp(split_end) - pd.Timedelta(days=window_days),
        freq=f"{step_days}D",
    )
    segment_ids = universe["segment_id"].astype(str).to_numpy()
    n_windows, n_segments = len(starts), len(segment_ids)
    shape = (n_windows, n_segments)
    fatal = np.zeros(shape, dtype=np.int16)
    injury = np.zeros(shape, dtype=np.int16)
    pdo = np.zeros(shape, dtype=np.int16)

    segment_index = pd.Series(np.arange(n_segments), index=segment_ids)
    events = crashes.loc[crashes["segment_id"].isin(segment_index.index)].copy()
    events["event_date"] = pd.to_datetime(events["event_date"])

    for window_index, start in enumerate(starts):
        end = start + pd.Timedelta(days=window_days)
        inside = events.loc[
            events["event_date"].ge(start) & events["event_date"].lt(end),
            ["segment_id", "severity_class"],
        ]
        if inside.empty:
            continue
        counts = inside.groupby(["segment_id", "severity_class"]).size().unstack(fill_value=0)
        columns = {"fatal": fatal, "injury": injury, "pdo": pdo}
        indices = segment_index.loc[counts.index].to_numpy()
        for severity, target in columns.items():
            if severity in counts:
                target[window_index, indices] = counts[severity].to_numpy(dtype=np.int16)

    fatal_flat = fatal.ravel()
    injury_flat = injury.ravel()
    pdo_flat = pdo.ravel()
    return pd.DataFrame(
        {
            "segment_id": np.tile(segment_ids, n_windows),
            "segment_type": "road_grid",
            "window_start": np.repeat(starts.to_numpy(), n_segments),
            "window_end": np.repeat(
                (starts + pd.Timedelta(days=window_days)).to_numpy(), n_segments
            ),
            "label": ((fatal_flat + injury_flat) > 0).astype(np.int8),
            "has_fatal": (fatal_flat > 0).astype(np.int8),
            "has_injury": (injury_flat > 0).astype(np.int8),
            "fatal_count": fatal_flat,
            "injury_count": injury_flat,
            "pdo_count": pdo_flat,
            "total_crashes": fatal_flat + injury_flat + pdo_flat,
        }
    )
