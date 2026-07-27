"""Download official VTrans speed-limit geometry with certificate dates."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString


URL = "https://maps.vtrans.vermont.gov/arcgis/rest/services/Master/VTrans2/FeatureServer/32/query"
OUTPUT = Path(__file__).resolve().parent / "vtrans_speed_limits.gpkg"


def main() -> None:
    frames = []
    offset = 0
    while True:
        response = requests.get(
            URL,
            params={
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "orderByFields": "OBJECTID",
                "resultOffset": offset,
                "resultRecordCount": 1_000,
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
        print(f"downloaded={offset}")
        if len(features) < 1_000:
            break
    frame = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
    frame.to_file(OUTPUT, layer="speed_limits", driver="GPKG")
    print(f"saved={OUTPUT} rows={len(frame)}")


if __name__ == "__main__":
    main()
