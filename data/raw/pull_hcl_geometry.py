"""Download official VTrans 2012-2016 high-crash locations."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString, Point


BASE_URL = "https://maps.vtrans.vermont.gov/arcgis/rest/services/Master/General/FeatureServer"
OUTPUT = Path(__file__).resolve().parent / "vtrans_hcl_2012_2016.gpkg"


def download_layer(layer_id: int) -> gpd.GeoDataFrame:
    """Download a small HCL layer using native Esri JSON geometry."""
    response = requests.get(
        f"{BASE_URL}/{layer_id}/query",
        params={
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "json",
        },
        timeout=120,
    )
    response.raise_for_status()
    records = []
    for feature in response.json().get("features", []):
        raw = feature.get("geometry", {})
        if "x" in raw:
            geometry = Point(raw["x"], raw["y"])
        else:
            paths = raw.get("paths", [])
            if not paths:
                continue
            geometry = (
                LineString(paths[0])
                if len(paths) == 1
                else MultiLineString([LineString(path) for path in paths])
            )
        records.append({**feature["attributes"], "geometry": geometry})
    if not records:
        raise RuntimeError(f"Layer {layer_id} returned no features")
    return gpd.GeoDataFrame(pd.DataFrame(records), geometry="geometry", crs=4326)


def main() -> None:
    intersections = download_layer(47)
    segments = download_layer(48)
    intersections.to_file(OUTPUT, layer="hcl_intersections", driver="GPKG")
    segments.to_file(OUTPUT, layer="hcl_segments", driver="GPKG")
    print(f"saved={OUTPUT} intersections={len(intersections)} segments={len(segments)}")


if __name__ == "__main__":
    main()
