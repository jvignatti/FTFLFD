import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_road_grid_universe,
    build_grid_dominant_corridors,
    build_road_grid_static_features,
    build_grid_aadt_features,
    build_grid_historical_aadt_panel,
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


def test_static_geometry_features_cover_every_universe_cell():
    roads = gpd.GeoDataFrame(
        {
            "AOTCLASS": [3],
            "FUNCL": [3],
            "NHS": [1],
            "SPEEDLIMIT": [50],
            "StartNodeI": [1],
            "EndNodeID": [2],
            "geometry": [LineString([(-72.50, 44.00), (-72.47, 44.00)])],
        },
        crs=4326,
    )
    universe = build_road_grid_universe(roads)
    features = build_road_grid_static_features(roads, universe)
    assert len(features) == len(universe)
    assert not features.isna().any().any()
    assert features["road_length_km"].gt(0).all()
    assert features["road_piece_count"].eq(1).all()


def test_aadt_exposure_is_defined_for_measured_and_unmeasured_cells():
    roads = gpd.GeoDataFrame(
        geometry=[LineString([(-72.50, 44.00), (-72.47, 44.00)])], crs=4326
    )
    universe = build_road_grid_universe(roads)
    aadt = gpd.GeoDataFrame(
        {"AADT": [1_000], "geometry": [LineString([(-72.50, 44.00), (-72.495, 44.00)])]},
        crs=4326,
    )
    features = build_grid_aadt_features(aadt, universe)
    assert len(features) == len(universe)
    assert not features.isna().any().any()
    assert features["has_measured_aadt_link"].sum() >= 1
    assert features["log1p_aadt_exposure_km"].max() > 0


def test_dominant_corridor_covers_every_road_cell():
    roads = gpd.GeoDataFrame(
        {
            "TWN_LR": ["V007-0208"],
            "ETE_LR": ["U007"],
            "CTCODE": ["0208"],
            "RTNAME": ["US-7"],
            "RDNAME": ["US ROUTE 7"],
            "geometry": [LineString([(-72.50, 44.00), (-72.47, 44.00)])],
        },
        crs=4326,
    )
    universe = build_road_grid_universe(roads)
    corridors = build_grid_dominant_corridors(roads, universe)
    assert len(corridors) == len(universe)
    assert corridors["corridor_id"].eq("V007-0208").all()
    assert corridors["network_corridor_id"].eq("U007").all()
    assert corridors["corridor_dominance"].eq(1.0).all()


def test_historical_aadt_panel_keeps_years_separate():
    roads = gpd.GeoDataFrame(
        geometry=[LineString([(-72.50, 44.00), (-72.49, 44.00)])], crs=4326
    )
    universe = build_road_grid_universe(roads)
    aadt = gpd.GeoDataFrame(
        {
            "AADT2010": [100.0],
            "AADT2011": [200.0],
            "AADT2012": [400.0],
            "AADT2013": [800.0],
            "geometry": [LineString([(-72.50, 44.00), (-72.49, 44.00)])],
        },
        crs=4326,
    )
    panel = build_grid_historical_aadt_panel(
        aadt, universe, (2010, 2011, 2012, 2013)
    )
    one_cell = panel.loc[panel["segment_id"].eq(universe.iloc[0]["segment_id"])]
    assert one_cell["aadt_exposure_year"].tolist() == [2010, 2011, 2012, 2013]
    assert one_cell["log1p_aadt_exposure_km"].is_monotonic_increasing
    assert one_cell.iloc[-1]["aadt_log_change_3y"] > 0
