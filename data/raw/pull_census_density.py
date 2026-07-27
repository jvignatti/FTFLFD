"""Download 2015 Census tract geometry and ACS population for Vermont."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
TRACT_URL = "https://www2.census.gov/geo/tiger/TIGER2015/TRACT/tl_2015_50_tract.zip"
GAZETTEER_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "Gaz_tracts_national.zip"
)
OUTPUT = Path(__file__).resolve().parent / "vermont_census2010_tract_density.gpkg"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tracts = gpd.read_file(TRACT_URL)
    population = pd.read_csv(
        GAZETTEER_URL,
        sep="\t",
        dtype={"GEOID": str},
        compression="zip",
    )
    population.columns = population.columns.str.strip()
    population = population.loc[population["USPS"].eq("VT")].copy()
    population["GEOID"] = population["GEOID"].astype(str).str.zfill(11)
    population["census2010_population"] = pd.to_numeric(
        population["POP10"], errors="coerce"
    )
    result = tracts.merge(
        population[["GEOID", "census2010_population"]],
        on="GEOID",
        how="left",
        validate="one_to_one",
    )
    projected = result.to_crs(32145)
    result["tract_area_km2"] = projected.area.to_numpy() / 1_000_000
    result["census2010_population_per_km2"] = (
        result["census2010_population"] / result["tract_area_km2"].clip(lower=1e-9)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_file(args.output, layer="census2010_tract_density", driver="GPKG")
    print(
        f"saved={args.output} rows={len(result)} "
        f"population={result['census2010_population'].sum():.0f}"
    )


if __name__ == "__main__":
    main()
