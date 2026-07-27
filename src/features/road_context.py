"""Coordinate-based joins to the authoritative VTrans road centerline."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROADS_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
ROAD_COLUMNS = [
    "FUNCL",
    "AOTCLASS",
    "RPCCLASS",
    "NHS",
    "UA",
    "SURFACETYP",
    "ONEWAY",
    "Facility_T",
    "SPEEDLIMIT",
]


def load_road_centerlines(path: Path = DEFAULT_ROADS_PATH) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Road geometry not found: {path}. Run "
            "data/raw/pull_road_centerline_geometry.py --download-archive"
        )
    roads = gpd.read_file(path, columns=ROAD_COLUMNS + ["geometry"])
    if roads.crs is None:
        raise ValueError("Road centerline has no coordinate reference system")
    if roads.geometry.isna().any():
        roads = roads.dropna(subset=["geometry"])
    return roads


def join_crashes_to_nearest_road(
    crashes: pd.DataFrame,
    roads: gpd.GeoDataFrame,
    *,
    max_distance_meters: float = 50.0,
) -> pd.DataFrame:
    """Attach nearest-road attributes without changing crash row cardinality."""
    required = {"latitude", "longitude"}
    if missing := required - set(crashes.columns):
        raise ValueError(f"Crashes missing coordinate columns: {sorted(missing)}")
    if max_distance_meters <= 0:
        raise ValueError("max_distance_meters must be positive")
    if roads.crs is None or not roads.crs.is_projected:
        raise ValueError("Roads must use a projected CRS with meter units")

    result = crashes.copy()
    result["_join_position"] = np.arange(len(result))
    valid = (
        result["latitude"].between(42.7, 45.1)
        & result["longitude"].between(-73.5, -71.4)
    )
    points = gpd.GeoDataFrame(
        result.loc[valid, ["_join_position"]].copy(),
        geometry=gpd.points_from_xy(
            result.loc[valid, "longitude"], result.loc[valid, "latitude"]
        ),
        crs="EPSG:4326",
    ).to_crs(roads.crs)
    road_fields = [column for column in ROAD_COLUMNS if column in roads.columns]
    joined = gpd.sjoin_nearest(
        points,
        roads[road_fields + ["geometry"]],
        how="left",
        max_distance=max_distance_meters,
        distance_col="road_distance_meters",
    )
    # Equidistant roads can duplicate a point. Prefer the closest, then the
    # lower FHWA functional-class code (major roads) deterministically.
    joined["_funcl_order"] = joined.get("FUNCL", pd.Series(index=joined.index)).fillna(999)
    joined = joined.sort_values(
        ["_join_position", "road_distance_meters", "_funcl_order"],
        na_position="last",
        kind="mergesort",
    ).drop_duplicates("_join_position", keep="first")

    attributes = joined.set_index("_join_position")[
        road_fields + ["road_distance_meters"]
    ]
    for column in attributes.columns:
        result[column] = result["_join_position"].map(attributes[column])
    return result.drop(columns="_join_position")

