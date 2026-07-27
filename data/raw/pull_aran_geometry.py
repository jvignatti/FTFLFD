"""Download official 2015 VTrans ARAN roadway grade/crossfall points."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point


BASE_URL = "https://maps.vtrans.vermont.gov/arcgis/rest/services/AMP/ARAN_Roadway_Data/FeatureServer"
OUTPUT = Path(__file__).resolve().parent / "vtrans_aran_2015.gpkg"


def download_layer(layer_id: int = 0, page_size: int = 2_000) -> gpd.GeoDataFrame:
    """Download one ARAN point layer in deterministic OBJECTID pages."""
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
        features = response.json().get("features", [])
        if not features:
            break
        records = []
        for feature in features:
            geometry = feature.get("geometry", {})
            if "x" in geometry and "y" in geometry:
                records.append(
                    {
                        **feature["attributes"],
                        "geometry": Point(geometry["x"], geometry["y"]),
                    }
                )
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
    frame = download_layer()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(args.output, layer="aran_2015", driver="GPKG")
    print(f"saved={args.output} rows={len(frame)}")


if __name__ == "__main__":
    main()
