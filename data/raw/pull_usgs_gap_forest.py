"""Derive fixed-grid forest adjacency from the pre-validation USGS GAP 2011 raster."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.road_grid_universe import build_road_grid_universe  # noqa: E402
from src.ingestion.loader import (  # noqa: E402
    GRID_CELL_LAT,
    GRID_CELL_LON,
    GRID_ORIGIN_LAT,
    GRID_ORIGIN_LON,
)


STAC_ROOT = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "gap"
VERMONT_BBOX = [-73.5, 42.7, -71.4, 45.1]
ROAD_PATH = ROOT / "data/raw/vtrans_centerline/Trans_RDS.shp"
RAW_DIR = ROOT / "data/raw/usgs_gap_2011"
OUTPUT = ROOT / "data/raw/usgs_gap_forest_grid.parquet"
MANIFEST = ROOT / "data/raw/usgs_gap_forest_manifest.json"
TREE_TERMS = (
    "forest",
    "woodland",
    "swamp",
    "plantation",
    "treed",
    "pine",
    "hardwood",
    "spruce",
    "hemlock",
)
SAMPLE_OFFSETS = tuple(
    (x_offset, y_offset)
    for y_offset in np.linspace(-0.5, 0.5, 5)
    for x_offset in np.linspace(-0.5, 0.5, 5)
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_collection() -> dict[str, object]:
    response = requests.get(f"{STAC_ROOT}/collections/{COLLECTION}", timeout=60)
    response.raise_for_status()
    return response.json()


def get_items() -> list[dict[str, object]]:
    response = requests.post(
        f"{STAC_ROOT}/search",
        json={"collections": [COLLECTION], "bbox": VERMONT_BBOX, "limit": 20},
        timeout=60,
    )
    response.raise_for_status()
    items = response.json()["features"]
    if len(items) != 4:
        raise RuntimeError(f"Expected four Vermont GAP tiles, received {len(items)}")
    return items


def download_items(items: list[dict[str, object]]) -> list[dict[str, object]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    records: list[dict[str, object]] = []
    for item in items:
        href = item["assets"]["data"]["href"]
        signed_response = session.get(
            "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
            params={"href": href},
            timeout=60,
        )
        signed_response.raise_for_status()
        signed_href = signed_response.json()["href"]
        target = RAW_DIR / f"{item['id']}.tif"
        if not target.exists():
            with session.get(signed_href, stream=True, timeout=120) as response:
                response.raise_for_status()
                with target.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        output.write(block)
        records.append(
            {
                "item_id": item["id"],
                "datetime": item["properties"]["datetime"],
                "href": href,
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
            }
        )
        print(item["id"], target.stat().st_size)
    return records


def forest_codes(collection: dict[str, object]) -> tuple[set[int], dict[int, str]]:
    entries = collection["item_assets"]["data"]["file:values"]
    labels = {int(entry["values"][0]): entry["summary"] for entry in entries}
    codes = {
        code
        for code, label in labels.items()
        if code and any(term in label.casefold() for term in TREE_TERMS)
    }
    if not codes:
        raise RuntimeError("No forest classes found in GAP class legend")
    return codes, labels


def build_features(items: list[dict[str, object]], codes: set[int]) -> pd.DataFrame:
    roads = gpd.read_file(ROAD_PATH)
    universe = build_road_grid_universe(roads)
    rows: list[dict[str, object]] = []
    for cell in universe.itertuples(index=False):
        center_lon = GRID_ORIGIN_LON + (cell.grid_col + 0.5) * GRID_CELL_LON
        center_lat = GRID_ORIGIN_LAT + (cell.grid_row + 0.5) * GRID_CELL_LAT
        for sample_index, (x_offset, y_offset) in enumerate(SAMPLE_OFFSETS):
            rows.append(
                {
                    "segment_id": cell.segment_id,
                    "sample_index": sample_index,
                    "longitude": center_lon + x_offset * GRID_CELL_LON,
                    "latitude": center_lat + y_offset * GRID_CELL_LAT,
                }
            )
    points = pd.DataFrame(rows)
    points["class_code"] = np.nan
    for item in items:
        path = RAW_DIR / f"{item['id']}.tif"
        with rasterio.open(path) as source:
            transformer = Transformer.from_crs(4326, source.crs, always_xy=True)
            x_coordinates, y_coordinates = transformer.transform(
                points["longitude"].to_numpy(), points["latitude"].to_numpy()
            )
            inside = (
                (x_coordinates >= source.bounds.left)
                & (x_coordinates < source.bounds.right)
                & (y_coordinates > source.bounds.bottom)
                & (y_coordinates <= source.bounds.top)
                & points["class_code"].isna().to_numpy()
            )
            positions = np.flatnonzero(inside)
            coordinates = zip(
                x_coordinates[positions], y_coordinates[positions], strict=True
            )
            values = np.array([value[0] for value in source.sample(coordinates)])
            points.loc[positions, "class_code"] = values
    if points["class_code"].isna().any():
        raise RuntimeError(f"Uncovered GAP samples: {points['class_code'].isna().sum()}")
    points["is_forest"] = points["class_code"].astype(int).isin(codes).astype(float)
    aggregate = points.groupby("segment_id").agg(
        usgs_gap_forest_fraction=("is_forest", "mean"),
        usgs_gap_center_is_forest=(
            "is_forest",
            lambda values: float(values.iloc[len(values) // 2]),
        ),
    )
    aggregate["usgs_gap_forest_edge"] = 4.0 * (
        aggregate["usgs_gap_forest_fraction"]
        * (1.0 - aggregate["usgs_gap_forest_fraction"])
    )
    return universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", validate="one_to_one"
    )


def main() -> None:
    collection = get_collection()
    items = get_items()
    provenance = download_items(items)
    codes, labels = forest_codes(collection)
    features = build_features(items, codes)
    features.to_parquet(OUTPUT, index=False)
    MANIFEST.write_text(
        json.dumps(
            {
                "source": "USGS GAP/LANDFIRE National Terrestrial Ecosystems 2011",
                "collection_url": f"{STAC_ROOT}/collections/{COLLECTION}",
                "mirror": "Microsoft Planetary Computer public STAC/COG",
                "bbox": VERMONT_BBOX,
                "tiles": provenance,
                "forest_terms": TREE_TERMS,
                "forest_codes": sorted(codes),
                "forest_labels": {str(code): labels[code] for code in sorted(codes)},
                "samples_per_cell": len(SAMPLE_OFFSETS),
                "road_cells": len(features),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(features.describe().to_string())


if __name__ == "__main__":
    main()
