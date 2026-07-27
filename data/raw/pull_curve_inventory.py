"""Download and extract the official September 2017 VTrans curve inventory."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import zipfile

import requests


URL = (
    "https://vtransmaps.vermont.gov/Maps/DataDistribution/"
    "Roadway_Safety_Data_Assessment/Curves_ARNOLD_2017_09.gdb.zip"
)
OUTPUT = Path(__file__).resolve().parent / "vtrans_curves_2017"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    response = requests.get(URL, timeout=300)
    response.raise_for_status()
    payload = response.content
    digest = hashlib.sha256(payload).hexdigest()

    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(args.output)
        members = archive.namelist()
    print(
        f"saved={args.output} bytes={len(payload)} sha256={digest} "
        f"members={len(members)}"
    )


if __name__ == "__main__":
    main()
