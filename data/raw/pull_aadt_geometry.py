"""Download official VTrans AADT polyline geometry with attributes."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString


BASE_URL = "https://maps.vtrans.vermont.gov/arcgis/rest/services/Layers/AADT/FeatureServer"
OUTPUT = Path(__file__).resolve().parent / "vtrans_aadt_geometry.gpkg"


def download_layer(layer_id: int, page_size: int = 1_000) -> gpd.GeoDataFrame:
    """Download one ArcGIS feature layer in deterministic OBJECTID pages."""
    frames = []
    offset = 0
    while True:
        response = requests.get(
            f"{BASE_URL}/{layer_id}/query",
            params={
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "orderByFields": "OBJECTID",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "json",
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        features = payload.get("features", [])
        if not features:
            break
        records = []
        for feature in features:
            paths = feature.get("geometry", {}).get("paths", [])
            if not paths:
                continue
            geometry = (
                LineString(paths[0])
                if len(paths) == 1
                else MultiLineString([LineString(path) for path in paths])
            )
            records.append({**feature["attributes"], "geometry": geometry})
        frames.append(gpd.GeoDataFrame(records, geometry="geometry", crs=4326))
        offset += len(features)
        print(f"layer={layer_id} downloaded={offset}")
        if len(features) < page_size:
            break
    if not frames:
        raise RuntimeError(f"Layer {layer_id} returned no features")
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    limited = download_layer(0)
    other = download_layer(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    limited.to_file(args.output, layer="aadt_limited", driver="GPKG")
    other.to_file(args.output, layer="aadt_other", driver="GPKG")
    print(f"saved={args.output} limited={len(limited)} other={len(other)}")


if __name__ == "__main__":
    main()
