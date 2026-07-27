import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_road_grid_universe,
    expand_crashes_to_neighbor_segments,
    generate_universe_windows,
)


def test_fixed_universe_generates_negative_cells_without_crashes():
    roads = gpd.GeoDataFrame(
        geometry=[LineString([(-72.50, 44.00), (-72.47, 44.00)])], crs=4326
    )
    universe = build_road_grid_universe(roads)
    assert len(universe) >= 3

    crashes = pd.DataFrame(
        {
            "latitude": [44.00],
            "longitude": [-72.495],
            "event_date": pd.to_datetime(["2020-01-10"]),
            "severity_class": ["fatal"],
        }
    )
    assigned = assign_road_grid_segments(crashes, universe)
    windows = generate_universe_windows(
        assigned,
        universe,
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-02-01"),
    )

    assert len(windows) == len(universe)
    assert windows["has_fatal"].sum() == 1
    assert (windows["label"] == 0).sum() == len(universe) - 1


def test_off_road_crash_is_not_allowed_to_create_a_prediction_unit():
    roads = gpd.GeoDataFrame(
        geometry=[LineString([(-72.50, 44.00), (-72.49, 44.00)])], crs=4326
    )
    universe = build_road_grid_universe(roads)
    crash = pd.DataFrame({"latitude": [43.0], "longitude": [-73.0]})
    assigned = assign_road_grid_segments(crash, universe)
    assert assigned.loc[0, "segment_type"] == "none"
    assert pd.isna(assigned.loc[0, "segment_id"])


def test_neighbor_expansion_targets_only_road_cells():
    roads = gpd.GeoDataFrame(
        geometry=[LineString([(-72.50, 44.00), (-72.47, 44.00)])], crs=4326
    )
    universe = build_road_grid_universe(roads)
    crash = pd.DataFrame(
        {
            "latitude": [44.00],
            "longitude": [-72.495],
            "event_date": pd.to_datetime(["2020-01-10"]),
            "severity_class": ["injury"],
        }
    )
    assigned = assign_road_grid_segments(crash, universe)
    expanded = expand_crashes_to_neighbor_segments(assigned, universe, radius=1)
    assert 1 <= len(expanded) <= 9
    assert set(expanded["segment_id"]).issubset(set(universe["segment_id"]))
    assert assigned.loc[0, "segment_id"] in set(expanded["segment_id"])
