"""Iteration 075: add official 2010 Census population density."""

from pathlib import Path

from src.training import run_iter_070 as configured


runner = configured.runner
runner.ITERATION = 75
runner.PARENT_ITERATION = 70
runner.SINGLE_CHANGE = "add 2010 Census tract population density and rurality"
runner.OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "iter_075"
runner.CENSUS_DENSITY_FEATURES.extend(
    [
        "log1p_census_population_density",
        "log1p_census_tract_population",
        "tract_area_km2",
        "census_rural_density",
    ]
)
runner.ALL_FEATURES.extend(runner.CENSUS_DENSITY_FEATURES)


if __name__ == "__main__":
    runner.main()
