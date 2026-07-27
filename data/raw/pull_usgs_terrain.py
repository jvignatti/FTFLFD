"""Download USGS 3DEP 1-arc-second DEM tiles and derive road-grid terrain features."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Geod, Transformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.road_grid_universe import build_road_grid_universe  # noqa: E402
from src.ingestion.loader import (  # noqa: E402
    GRID_CELL_LAT,
    GRID_CELL_LON,
    GRID_ORIGIN_LAT,
    GRID_ORIGIN_LON,
)


RAW_DIR = ROOT / "data/raw/usgs_3dep_1arcsec"
OUTPUT = ROOT / "data/raw/usgs_terrain_grid.parquet"
MANIFEST = ROOT / "data/raw/usgs_terrain_manifest.json"
ROAD_PATH = ROOT / "data/raw/vtrans_centerline/Trans_RDS.shp"
BASE_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current"
TILES = tuple(
    f"n{latitude:02d}w{longitude:03d}"
    for latitude in (43, 44, 45, 46)
    for longitude in (72, 73, 74)
)
OFFSETS = (
    (0.0, 0.0),
    (-0.5, 0.0),
    (0.5, 0.0),
    (0.0, -0.5),
    (0.0, 0.5),
    (-0.5, -0.5),
    (-0.5, 0.5),
    (0.5, -0.5),
    (0.5, 0.5),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_tiles() -> list[dict[str, object]]:
    """Download the fixed Vermont tile set and return immutable provenance."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    records: list[dict[str, object]] = []
    for tile in TILES:
        filename = f"USGS_1_{tile}.tif"
        url = f"{BASE_URL}/{tile}/{filename}"
        target = RAW_DIR / filename
        if not target.exists():
            with session.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with target.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        output.write(block)
        records.append(
            {
                "tile": tile,
                "url": url,
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
            }
        )
        print(tile, target.stat().st_size)
    return records


def tile_for_point(longitude: float, latitude: float) -> str:
    return f"n{math.ceil(latitude):02d}w{math.ceil(abs(longitude)):03d}"


def build_features() -> pd.DataFrame:
    """Sample nine locations per fixed road cell and aggregate terrain shape."""
    roads = gpd.read_file(ROAD_PATH)
    universe = build_road_grid_universe(roads)
    samples: list[dict[str, object]] = []
    for row in universe.itertuples(index=False):
        center_lon = GRID_ORIGIN_LON + (row.grid_col + 0.5) * GRID_CELL_LON
        center_lat = GRID_ORIGIN_LAT + (row.grid_row + 0.5) * GRID_CELL_LAT
        for sample_index, (x_offset, y_offset) in enumerate(OFFSETS):
            longitude = center_lon + x_offset * GRID_CELL_LON
            latitude = center_lat + y_offset * GRID_CELL_LAT
            samples.append(
                {
                    "segment_id": row.segment_id,
                    "sample_index": sample_index,
                    "longitude": longitude,
                    "latitude": latitude,
                    "tile": tile_for_point(longitude, latitude),
                }
            )
    points = pd.DataFrame(samples)
    points["elevation_m"] = np.nan
    for tile, positions in points.groupby("tile", sort=False).groups.items():
        path = RAW_DIR / f"USGS_1_{tile}.tif"
        with rasterio.open(path) as source:
            selected = points.loc[positions, ["longitude", "latitude"]]
            transformer = Transformer.from_crs(4326, source.crs, always_xy=True)
            x_coordinates, y_coordinates = transformer.transform(
                selected["longitude"].to_numpy(), selected["latitude"].to_numpy()
            )
            coordinates = zip(x_coordinates, y_coordinates, strict=True)
            values = np.array([value[0] for value in source.sample(coordinates)])
            if source.nodata is not None:
                values[np.isclose(values, source.nodata)] = np.nan
            points.loc[positions, "elevation_m"] = values

    matrix = points.pivot(
        index="segment_id", columns="sample_index", values="elevation_m"
    ).reindex(columns=range(len(OFFSETS)))
    result = pd.DataFrame(index=matrix.index)
    result["usgs_elevation_mean_m"] = matrix.mean(axis=1)
    result["usgs_elevation_relief_m"] = matrix.max(axis=1) - matrix.min(axis=1)
    result["usgs_elevation_std_m"] = matrix.std(axis=1)

    centers = points.loc[points["sample_index"].eq(0)].set_index("segment_id")
    geod = Geod(ellps="WGS84")
    horizontal_m = []
    vertical_m = []
    for point in centers.itertuples():
        _, _, width = geod.inv(
            point.longitude - 0.5 * GRID_CELL_LON,
            point.latitude,
            point.longitude + 0.5 * GRID_CELL_LON,
            point.latitude,
        )
        _, _, height = geod.inv(
            point.longitude,
            point.latitude - 0.5 * GRID_CELL_LAT,
            point.longitude,
            point.latitude + 0.5 * GRID_CELL_LAT,
        )
        horizontal_m.append(width)
        vertical_m.append(height)
    widths = pd.Series(horizontal_m, index=centers.index).reindex(matrix.index)
    heights = pd.Series(vertical_m, index=centers.index).reindex(matrix.index)
    east_west = (matrix[2] - matrix[1]) / widths
    north_south = (matrix[4] - matrix[3]) / heights
    result["usgs_terrain_grade_percent"] = 100.0 * np.sqrt(
        east_west.pow(2) + north_south.pow(2)
    )
    return universe[["segment_id"]].merge(
        result.reset_index(), on="segment_id", validate="one_to_one"
    )


def main() -> None:
    provenance = download_tiles()
    features = build_features()
    if features.isna().any().any():
        raise RuntimeError(f"Terrain feature gaps: {features.isna().sum().to_dict()}")
    features.to_parquet(OUTPUT, index=False)
    MANIFEST.write_text(
        json.dumps(
            {
                "source": "USGS 3DEP 1 arc-second current seamless DEM",
                "product_url": "https://www.usgs.gov/the-national-map-data-delivery/gis-data-download",
                "tiles": provenance,
                "road_cells": len(features),
                "sampling_offsets": OFFSETS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(features.describe().to_string())


if __name__ == "__main__":
    main()
