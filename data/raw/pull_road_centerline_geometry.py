"""Download authoritative VTrans road centerlines with geometry.

The existing ``road_centerline.csv`` intentionally omitted geometry and cannot
support a coordinate join. This script writes a separate GeoJSON file and does
not alter any existing raw asset.
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_URL = (
    "https://maps.vtrans.vermont.gov/arcgis/rest/services/"
    "Master/General/FeatureServer/39/query"
)
OUTPUT_PATH = SCRIPT_DIR / "road_centerline_geometry.geojson"
ARCHIVE_URL = (
    "https://vtransmaps.vermont.gov/Maps/DataDistribution/"
    "Shapefiles_for_Travel_Demand_Model/Trans_RDS.zip"
)
ARCHIVE_PATH = SCRIPT_DIR / "Trans_RDS.zip"
ARCHIVE_DIR = SCRIPT_DIR / "vtrans_centerline"
PAGE_SIZE = 500
FIELDS = ",".join(
    [
        "OBJECTID",
        "FUNCL",
        "AOTCLASS",
        "RPCCLASS",
        "NHS",
        "UA",
        "SURFACETYPE",
        "ONEWAY",
        "Facility_Type",
        "SPEEDLIMIT",
        "ARCMILES",
    ]
)


def probe() -> None:
    variants = [
        {"where": "OBJECTID=1", "outFields": "OBJECTID,FUNCL", "returnGeometry": "true", "f": "json"},
        {"objectIds": "1", "outFields": "OBJECTID,FUNCL", "returnGeometry": "true", "f": "json"},
        {"where": "OBJECTID=1", "outFields": "OBJECTID,FUNCL", "returnGeometry": "false", "f": "json"},
    ]
    with requests.Session() as session:
        for params in variants:
            response = session.get(BASE_URL, params=params, timeout=120)
            print(response.url)
            print(response.status_code, response.headers.get("content-type"))
            print(response.text[:1_000])


def download_archive() -> None:
    with requests.get(ARCHIVE_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        with ARCHIVE_PATH.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        archive.extractall(ARCHIVE_DIR)
    print(f"Saved archive to {ARCHIVE_PATH}")
    print(f"Extracted files to {ARCHIVE_DIR}")


def main() -> None:
    features = []
    offset = 0
    with requests.Session() as session:
        while True:
            params = {
                    "where": "1=1",
                    "outFields": FIELDS,
                    "returnGeometry": "true",
                    "f": "json",
                    "resultOffset": offset,
                    "resultRecordCount": PAGE_SIZE,
                    "orderByFields": "OBJECTID ASC",
                    "returnM": "false",
                    "returnZ": "false",
                }
            page = None
            for attempt in range(5):
                response = session.get(BASE_URL, params=params, timeout=120)
                response.raise_for_status()
                try:
                    page = response.json()
                    break
                except requests.exceptions.JSONDecodeError:
                    if attempt == 4:
                        snippet = response.text[:500].replace("\n", " ")
                        raise RuntimeError(f"Non-JSON ArcGIS response: {snippet}")
                    time.sleep(2**attempt)
            assert page is not None
            if "error" in page:
                raise RuntimeError(page["error"])
            page_features = []
            for feature in page.get("features", []):
                paths = feature.get("geometry", {}).get("paths", [])
                if not paths:
                    continue
                geometry = (
                    {"type": "LineString", "coordinates": paths[0]}
                    if len(paths) == 1
                    else {"type": "MultiLineString", "coordinates": paths}
                )
                page_features.append(
                    {
                        "type": "Feature",
                        "properties": feature["attributes"],
                        "geometry": geometry,
                    }
                )
            if not page_features:
                break
            features.extend(page_features)
            print(f"Fetched {len(page_features):,}; total {len(features):,}")
            if len(page_features) < PAGE_SIZE:
                break
            offset += len(page_features)

    payload = {
        "type": "FeatureCollection",
        "name": "VTrans_ALL_ROADS",
        "crs": {"type": "name", "properties": {"name": "EPSG:32145"}},
        "features": features,
    }
    OUTPUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {len(features):,} features to {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--download-archive", action="store_true")
    arguments = parser.parse_args()
    if arguments.probe:
        probe()
    elif arguments.download_archive:
        download_archive()
    else:
        main()
