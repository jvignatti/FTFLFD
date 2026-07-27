"""Outcome-independent road-grid prediction universe.

The historical window generator derives its segment universe from crashes inside
each split.  That makes future crash occurrence determine which negative rows
exist.  This module instead derives a fixed universe from road geometry and
uses the same universe for every split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import box

from src.ingestion.loader import (
    GRID_CELL_LAT,
    GRID_CELL_LON,
    GRID_ORIGIN_LAT,
    GRID_ORIGIN_LON,
)


def grid_segment_id(row: int, col: int) -> str:
    """Return the canonical road-grid identifier."""
    return f"GRID_{int(row)}_{int(col)}"


def build_road_grid_universe(roads: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return every fixed grid cell intersected by at least one road geometry."""
    if roads.crs is None:
        raise ValueError("Road geometries require a declared CRS")

    work = roads.loc[roads.geometry.notna() & ~roads.geometry.is_empty, ["geometry"]]
    if work.empty:
        raise ValueError("No valid road geometries")
    work = work.to_crs(4326)

    min_lon, min_lat, max_lon, max_lat = work.total_bounds
    min_row = max(0, int(np.floor((min_lat - GRID_ORIGIN_LAT) / GRID_CELL_LAT)))
    max_row = int(np.floor((max_lat - GRID_ORIGIN_LAT) / GRID_CELL_LAT))
    min_col = max(0, int(np.floor((min_lon - GRID_ORIGIN_LON) / GRID_CELL_LON)))
    max_col = int(np.floor((max_lon - GRID_ORIGIN_LON) / GRID_CELL_LON))

    records: list[tuple[int, int, object]] = []
    for row in range(min_row, max_row + 1):
        south = GRID_ORIGIN_LAT + row * GRID_CELL_LAT
        north = south + GRID_CELL_LAT
        for col in range(min_col, max_col + 1):
            west = GRID_ORIGIN_LON + col * GRID_CELL_LON
            east = west + GRID_CELL_LON
            records.append((row, col, box(west, south, east, north)))

    grid = gpd.GeoDataFrame(
        records, columns=["grid_row", "grid_col", "geometry"], crs=4326
    )
    intersected = gpd.sjoin(
        grid, work, how="inner", predicate="intersects"
    ).index.unique()
    result = grid.loc[intersected, ["grid_row", "grid_col"]].copy()
    result["segment_id"] = [
        grid_segment_id(row, col)
        for row, col in zip(result["grid_row"], result["grid_col"], strict=True)
    ]
    result["segment_type"] = "road_grid"
    return result.sort_values(["grid_row", "grid_col"]).reset_index(drop=True)


def build_grid_dominant_corridors(
    roads: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Assign each road cell its longest clipped town-route corridor."""
    required = {"TWN_LR", "ETE_LR", "CTCODE", "RTNAME", "RDNAME", "geometry"}
    missing = required.difference(roads.columns)
    if missing:
        raise ValueError(f"Missing corridor columns: {sorted(missing)}")
    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326).to_crs(32145)
    work = roads.loc[
        roads.geometry.notna() & ~roads.geometry.is_empty,
        ["TWN_LR", "ETE_LR", "CTCODE", "RTNAME", "RDNAME", "geometry"],
    ].to_crs(32145)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="intersects")
    cell_geometries = grid.geometry.reindex(joined["index_right"]).reset_index(drop=True)
    road_geometries = joined.geometry.reset_index(drop=True)
    joined = joined.reset_index(drop=True)
    joined["clipped_length_m"] = shapely.length(
        shapely.intersection(road_geometries.array, cell_geometries.array)
    )
    town_route = joined["TWN_LR"].fillna("").astype(str).str.strip()
    fallback = (
        joined["CTCODE"].fillna("UNK").astype(str)
        + "_"
        + joined["RTNAME"].fillna(joined["RDNAME"]).fillna("UNKNOWN").astype(str)
    )
    joined["corridor_id"] = town_route.where(~town_route.isin(["", "-"]), fallback)
    end_to_end = joined["ETE_LR"].fillna("").astype(str).str.strip()
    joined["network_corridor_id"] = end_to_end.where(
        ~end_to_end.isin(["", "-"]), joined["corridor_id"]
    )
    corridor_lengths = (
        joined.groupby(
            ["segment_id", "corridor_id", "network_corridor_id"], as_index=False
        )["clipped_length_m"]
        .sum()
        .sort_values(
            ["segment_id", "clipped_length_m", "corridor_id"],
            ascending=[True, False, True],
        )
    )
    dominant = corridor_lengths.drop_duplicates("segment_id")
    totals = corridor_lengths.groupby("segment_id")["clipped_length_m"].sum()
    dominant = dominant.join(totals.rename("total_road_length_m"), on="segment_id")
    dominant["corridor_dominance"] = (
        dominant["clipped_length_m"] / dominant["total_road_length_m"].clip(lower=1e-9)
    )
    return universe[["segment_id"]].merge(
        dominant[
            ["segment_id", "corridor_id", "network_corridor_id", "corridor_dominance"]
        ],
        on="segment_id",
        how="left",
        validate="one_to_one",
    )


def assign_road_grid_segments(
    crashes: pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Assign crashes to the fixed road grid; unmatched rows receive no segment."""
    required = {"latitude", "longitude"}
    missing = required.difference(crashes.columns)
    if missing:
        raise ValueError(f"Missing crash columns: {sorted(missing)}")

    work = crashes.copy()
    valid = (
        work["latitude"].between(42.7, 45.1)
        & work["longitude"].between(-73.5, -71.4)
    )
    work["grid_row"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    work["grid_col"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    work.loc[valid, "grid_row"] = np.floor(
        (work.loc[valid, "latitude"] - GRID_ORIGIN_LAT) / GRID_CELL_LAT
    ).astype(int)
    work.loc[valid, "grid_col"] = np.floor(
        (work.loc[valid, "longitude"] - GRID_ORIGIN_LON) / GRID_CELL_LON
    ).astype(int)

    lookup = universe[["grid_row", "grid_col", "segment_id"]].drop_duplicates()
    work = work.drop(columns=["segment_id", "segment_type"], errors="ignore").merge(
        lookup, on=["grid_row", "grid_col"], how="left", validate="many_to_one"
    )
    work["segment_type"] = np.where(
        work["segment_id"].notna(), "road_grid", "none"
    )
    return work


def expand_crashes_to_neighbor_segments(
    crashes: pd.DataFrame,
    universe: pd.DataFrame,
    radius: int = 1,
) -> pd.DataFrame:
    """Map each crash to road cells within a Chebyshev neighborhood.

    The returned ``segment_id`` is the receiving cell, allowing the existing
    expanding-rate implementation to calculate leakage-safe neighborhood
    histories without special temporal logic.
    """
    if radius < 0:
        raise ValueError("radius must be non-negative")
    required = {"grid_row", "grid_col", "event_date", "severity_class"}
    missing = required.difference(crashes.columns)
    if missing:
        raise ValueError(f"Missing crash columns: {sorted(missing)}")

    events = crashes.dropna(subset=["grid_row", "grid_col"]).copy()
    if "OBJECTID" not in events:
        events["OBJECTID"] = np.arange(len(events))
    lookup = universe[["grid_row", "grid_col", "segment_id"]].rename(
        columns={
            "grid_row": "target_grid_row",
            "grid_col": "target_grid_col",
            "segment_id": "target_segment_id",
        }
    )
    parts = []
    for row_offset in range(-radius, radius + 1):
        for col_offset in range(-radius, radius + 1):
            part = events.copy()
            part["target_grid_row"] = part["grid_row"].astype(int) + row_offset
            part["target_grid_col"] = part["grid_col"].astype(int) + col_offset
            part = part.merge(
                lookup,
                on=["target_grid_row", "target_grid_col"],
                how="inner",
                validate="many_to_one",
            )
            part["segment_id"] = part["target_segment_id"]
            part["segment_type"] = "road_grid"
            parts.append(
                part[
                    [
                        "OBJECTID",
                        "segment_id",
                        "segment_type",
                        "event_date",
                        "severity_class",
                    ]
                ]
            )
    return pd.concat(parts, ignore_index=True)


def build_grid_aran_features(
    points: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate historically collected ARAN grade/crossfall points by road cell."""
    required = {"GRADE", "XFALL", "LANE_WIDTH", "GPS_ELEV", "geometry"}
    missing = required.difference(points.columns)
    if missing:
        raise ValueError(f"Missing ARAN columns: {sorted(missing)}")
    work = points.loc[points.geometry.notna() & ~points.geometry.is_empty].to_crs(4326)
    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="within")
    joined["abs_grade"] = pd.to_numeric(joined["GRADE"], errors="coerce").abs()
    joined["abs_xfall"] = pd.to_numeric(joined["XFALL"], errors="coerce").abs()
    joined["lane_width"] = pd.to_numeric(joined["LANE_WIDTH"], errors="coerce")
    joined["gps_elevation"] = pd.to_numeric(joined["GPS_ELEV"], errors="coerce")
    aggregate = joined.groupby("segment_id").agg(
        aran_abs_grade_mean=("abs_grade", "mean"),
        aran_abs_grade_max=("abs_grade", "max"),
        aran_abs_xfall_mean=("abs_xfall", "mean"),
        aran_lane_width_mean=("lane_width", "mean"),
        aran_point_count=("abs_grade", "size"),
        aran_elevation_mean=("gps_elevation", "mean"),
        aran_elevation_min=("gps_elevation", "min"),
        aran_elevation_max=("gps_elevation", "max"),
    )
    aggregate["aran_elevation_range"] = (
        aggregate["aran_elevation_max"] - aggregate["aran_elevation_min"]
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["has_aran_measurement"] = result["aran_point_count"].notna().astype(int)
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_grid_curve_inventory_features(
    curves: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate the historically available 2017 VTrans curve inventory by cell."""
    required = {
        "Degrees",
        "MIRE_RADIUS",
        "MIRE_LENGTH",
        "DIRECTION",
        "Feature_Type",
        "LOC_ERROR",
        "geometry",
    }
    missing = required.difference(curves.columns)
    if missing:
        raise ValueError(f"Missing curve-inventory columns: {sorted(missing)}")

    work = curves.loc[
        curves.geometry.notna()
        & ~curves.geometry.is_empty
        & curves["LOC_ERROR"].eq("NO ERROR")
    ].to_crs(4326).copy()
    work["curve_degree"] = pd.to_numeric(work["Degrees"], errors="coerce")
    work["curve_radius"] = pd.to_numeric(work["MIRE_RADIUS"], errors="coerce")
    work["curve_length"] = pd.to_numeric(work["MIRE_LENGTH"], errors="coerce")
    work["is_curve"] = work["DIRECTION"].isin(["Left", "Right"]).astype(float)
    work["is_compound"] = work["Feature_Type"].isin(
        ["Compound", "Reverse", "Reverse Compound"]
    ).astype(float)
    # The source uses 1e28 as its straight-line/infinite-radius sentinel.
    work.loc[~work["curve_radius"].between(1.0, 1_000_000.0), "curve_radius"] = np.nan
    work["inverse_radius"] = 1.0 / work["curve_radius"]
    work["sharp_curve"] = (
        work["is_curve"].eq(1.0) & work["curve_degree"].ge(6.0)
    ).astype(float)
    actual_curve = work["is_curve"].eq(1.0)
    work["actual_curve_degree"] = work["curve_degree"].where(actual_curve)
    work["actual_curve_inverse_radius"] = work["inverse_radius"].where(actual_curve)
    work["actual_curve_length"] = work["curve_length"].where(actual_curve, 0.0)
    work["sharp_curve_length"] = work["curve_length"].where(
        work["sharp_curve"].eq(1.0), 0.0
    )

    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="intersects")
    aggregate = joined.groupby("segment_id").agg(
        curve_inventory_piece_count=("curve_degree", "size"),
        curve_inventory_degree_mean=("curve_degree", "mean"),
        curve_inventory_degree_max=("curve_degree", "max"),
        curve_inventory_inverse_radius_mean=("inverse_radius", "mean"),
        curve_inventory_inverse_radius_max=("inverse_radius", "max"),
        curve_inventory_length_sum=("curve_length", "sum"),
        curve_inventory_curve_fraction=("is_curve", "mean"),
        curve_inventory_compound_fraction=("is_compound", "mean"),
        curve_inventory_sharp_fraction=("sharp_curve", "mean"),
        curve_only_count=("actual_curve_degree", "count"),
        curve_only_degree_mean=("actual_curve_degree", "mean"),
        curve_only_degree_max=("actual_curve_degree", "max"),
        curve_only_inverse_radius_mean=("actual_curve_inverse_radius", "mean"),
        curve_only_inverse_radius_max=("actual_curve_inverse_radius", "max"),
        curve_only_length_sum=("actual_curve_length", "sum"),
        curve_only_sharp_length_sum=("sharp_curve_length", "sum"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["has_curve_inventory"] = result["curve_inventory_piece_count"].notna().astype(int)
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_grid_vertical_curve_features(
    vertical_curves: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate quality-controlled 2012-2013 VTrans vertical geometry by cell."""
    required = {
        "YEAR",
        "TYPE",
        "LENGTH",
        "SLOPE_F",
        "SLOPE_T",
        "A",
        "K",
        "DEVIATION_FLAG",
        "geometry",
    }
    missing = required.difference(vertical_curves.columns)
    if missing:
        raise ValueError(f"Missing vertical-curve columns: {sorted(missing)}")

    year = pd.to_numeric(vertical_curves["YEAR"], errors="coerce")
    deviation = pd.to_numeric(vertical_curves["DEVIATION_FLAG"], errors="coerce")
    work = vertical_curves.loc[
        vertical_curves.geometry.notna()
        & ~vertical_curves.geometry.is_empty
        & year.between(1900, 2019)
        & deviation.eq(0)
    ].to_crs(4326).copy()
    for column in ("LENGTH", "SLOPE_F", "SLOPE_T", "A", "K"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    # Discard implausible grade artifacts visible in the source tails.
    work["abs_slope_max"] = work[["SLOPE_F", "SLOPE_T"]].abs().max(axis=1)
    work.loc[work["abs_slope_max"].gt(30.0), "abs_slope_max"] = np.nan
    work["abs_grade_change"] = work["A"].abs().where(work["A"].abs().le(30.0))
    work["vertical_k"] = work["K"].where(work["K"].between(0.1, 1_000.0))
    work["is_crest"] = work["TYPE"].eq("Crest").astype(float)
    work["is_sag"] = work["TYPE"].eq("Sag").astype(float)
    work["is_vertical_curve"] = work["TYPE"].isin(["Crest", "Sag"]).astype(float)
    work["vertical_curve_length"] = work["LENGTH"].where(
        work["is_vertical_curve"].eq(1.0), 0.0
    )

    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="intersects")
    aggregate = joined.groupby("segment_id").agg(
        vertical_record_count=("TYPE", "size"),
        vertical_curve_fraction=("is_vertical_curve", "mean"),
        vertical_crest_fraction=("is_crest", "mean"),
        vertical_sag_fraction=("is_sag", "mean"),
        vertical_length_sum=("vertical_curve_length", "sum"),
        vertical_abs_slope_mean=("abs_slope_max", "mean"),
        vertical_abs_slope_max=("abs_slope_max", "max"),
        vertical_grade_change_mean=("abs_grade_change", "mean"),
        vertical_grade_change_max=("abs_grade_change", "max"),
        vertical_k_mean=("vertical_k", "mean"),
        vertical_k_min=("vertical_k", "min"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["has_vertical_inventory"] = result["vertical_record_count"].notna().astype(int)
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_grid_intersection_inventory_features(
    nodes: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate the March 2018 VTrans intersection-node inventory by cell."""
    required = {
        "NodeLegCount",
        "Complex",
        "NotAtGrade",
        "IsInterchange",
        "NodeMinAngle",
        "DividedStartEnd",
        "geometry",
    }
    missing = required.difference(nodes.columns)
    if missing:
        raise ValueError(f"Missing intersection-inventory columns: {sorted(missing)}")

    work = nodes.loc[nodes.geometry.notna() & ~nodes.geometry.is_empty].to_crs(4326).copy()
    for column in (
        "NodeLegCount",
        "Complex",
        "NotAtGrade",
        "IsInterchange",
        "NodeMinAngle",
        "DividedStartEnd",
    ):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work["is_intersection"] = work["NodeLegCount"].ge(3).astype(float)
    work["is_four_plus_leg"] = work["NodeLegCount"].ge(4).astype(float)
    work["is_complex_node"] = work["Complex"].fillna(0).gt(0).astype(float)
    work["is_interchange_node"] = work["IsInterchange"].fillna(0).eq(1).astype(float)
    work["is_not_at_grade"] = work["NotAtGrade"].fillna(0).eq(1).astype(float)
    work["is_divided_transition"] = work["DividedStartEnd"].fillna(0).ne(0).astype(float)
    work["intersection_min_angle"] = work["NodeMinAngle"].where(
        work["is_intersection"].eq(1.0) & work["NodeMinAngle"].between(1, 180)
    )

    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="within")
    aggregate = joined.groupby("segment_id").agg(
        intersection_node_count=("NodeLegCount", "size"),
        intersection_count=("is_intersection", "sum"),
        intersection_max_legs=("NodeLegCount", "max"),
        intersection_four_plus_count=("is_four_plus_leg", "sum"),
        intersection_complex_count=("is_complex_node", "sum"),
        intersection_interchange_count=("is_interchange_node", "sum"),
        intersection_not_at_grade_count=("is_not_at_grade", "sum"),
        intersection_divided_transition_count=("is_divided_transition", "sum"),
        intersection_angle_mean=("intersection_min_angle", "mean"),
        intersection_angle_min=("intersection_min_angle", "min"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["has_intersection_inventory"] = result["intersection_node_count"].notna().astype(int)
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_grid_traffic_research_features(
    intersections: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate the pre-validation VTrans traffic-research intersection roster."""
    required = {"ON_MASTER_SCHEDULE_", "geometry"}
    missing = required.difference(intersections.columns)
    if missing:
        raise ValueError(f"Missing traffic-research columns: {sorted(missing)}")
    work = intersections.loc[
        intersections.geometry.notna() & ~intersections.geometry.is_empty
    ].to_crs(4326).copy()
    work["on_master_schedule"] = pd.to_numeric(
        work["ON_MASTER_SCHEDULE_"], errors="coerce"
    ).fillna(0.0)
    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="within")
    aggregate = joined.groupby("segment_id").agg(
        traffic_research_intersection_count=("on_master_schedule", "size"),
        traffic_research_scheduled_count=("on_master_schedule", "sum"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result = result.fillna(0.0)
    return result


def build_grid_census_density_features(
    tracts: gpd.GeoDataFrame, universe: pd.DataFrame
) -> pd.DataFrame:
    """Attach pre-validation Census population density to road-cell centroids."""
    required = {
        "census2010_population",
        "census2010_population_per_km2",
        "tract_area_km2",
        "geometry",
    }
    missing = required.difference(tracts.columns)
    if missing:
        raise ValueError(f"Missing Census density columns: {sorted(missing)}")
    points = universe[["segment_id", "grid_row", "grid_col"]].copy()
    points["geometry"] = gpd.points_from_xy(
        GRID_ORIGIN_LON + (points["grid_col"] + 0.5) * GRID_CELL_LON,
        GRID_ORIGIN_LAT + (points["grid_row"] + 0.5) * GRID_CELL_LAT,
    )
    centroids = gpd.GeoDataFrame(points, geometry="geometry", crs=4326)
    source = tracts.to_crs(4326)[list(required)]
    joined = gpd.sjoin(centroids, source, how="left", predicate="within")
    result = joined[[
        "segment_id",
        "census2010_population",
        "census2010_population_per_km2",
        "tract_area_km2",
    ]].drop_duplicates("segment_id")
    result["log1p_census_population_density"] = np.log1p(
        result["census2010_population_per_km2"].clip(lower=0)
    )
    result["log1p_census_tract_population"] = np.log1p(
        result["census2010_population"].clip(lower=0)
    )
    result["census_rural_density"] = (
        result["census2010_population_per_km2"].lt(50)
    ).astype(float)
    return universe[["segment_id"]].merge(
        result,
        on="segment_id",
        how="left",
        validate="one_to_one",
    ).fillna(0.0)


def build_grid_hcl_features(
    intersections: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate the official 2012-2016 high-crash inventory by road cell."""
    required = {"Crashes", "Fatalities", "geometry"}
    for name, frame in (("intersections", intersections), ("segments", segments)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing HCL {name} columns: {sorted(missing)}")
    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    parts = []
    for frame in (intersections, segments):
        work = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].to_crs(4326)
        if "Severity_Index" not in work and "SeverityIndex" in work:
            work = work.rename(columns={"SeverityIndex": "Severity_Index"})
        if "Severity_Index" not in work:
            raise ValueError("Missing HCL severity-index column")
        joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="intersects")
        for column in ("Crashes", "Fatalities", "Severity_Index"):
            joined[column] = pd.to_numeric(joined[column], errors="coerce").fillna(0.0)
        parts.append(joined[["segment_id", "Crashes", "Fatalities", "Severity_Index"]])
    joined = pd.concat(parts, ignore_index=True)
    aggregate = joined.groupby("segment_id").agg(
        hcl_feature_count=("Crashes", "size"),
        hcl_crashes_sum=("Crashes", "sum"),
        hcl_fatalities_sum=("Fatalities", "sum"),
        hcl_severity_index_max=("Severity_Index", "max"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["is_2012_2016_hcl"] = result["hcl_feature_count"].notna().astype(int)
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_grid_road_width_features(
    widths: gpd.GeoDataFrame, universe: pd.DataFrame, cutoff_year: int = 2019
) -> pd.DataFrame:
    """Aggregate explicitly pre-cutoff VTrans lane/shoulder inventory by cell."""
    numeric = [
        "Through_Lanes",
        "Median_Width",
        "Shoulder_Width_R",
        "Shoulder_Width_L",
        "TOTAL_LANES",
    ]
    required = {"ProjectYear", "Divided_Section", "geometry", *numeric}
    missing = required.difference(widths.columns)
    if missing:
        raise ValueError(f"Missing road-width columns: {sorted(missing)}")
    project_year = pd.to_numeric(widths["ProjectYear"], errors="coerce")
    work = widths.loc[project_year.between(1900, cutoff_year)].to_crs(4326).copy()
    for column in numeric:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work["is_divided"] = (
        work["Divided_Section"].astype(str).str.upper().isin(["Y", "YES", "1"])
    ).astype(float)
    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="intersects")
    aggregate = joined.groupby("segment_id").agg(
        width_through_lanes_max=("Through_Lanes", "max"),
        width_total_lanes_max=("TOTAL_LANES", "max"),
        width_median_mean=("Median_Width", "mean"),
        width_shoulder_right_mean=("Shoulder_Width_R", "mean"),
        width_shoulder_left_mean=("Shoulder_Width_L", "mean"),
        width_divided_fraction=("is_divided", "mean"),
        width_record_count=("ProjectYear", "size"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["has_precutoff_width"] = result["width_record_count"].notna().astype(int)
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_grid_certified_speed_features(
    speeds: gpd.GeoDataFrame, universe: pd.DataFrame, cutoff: str = "2019-12-31"
) -> pd.DataFrame:
    """Aggregate only speed-limit records certified by the validation cutoff."""
    required = {"DATE_CERT", "SPEED_LIMIT", "geometry"}
    missing = required.difference(speeds.columns)
    if missing:
        raise ValueError(f"Missing speed-limit columns: {sorted(missing)}")
    certificate_date = pd.to_datetime(speeds["DATE_CERT"], unit="ms", errors="coerce")
    limit = pd.to_numeric(speeds["SPEED_LIMIT"], errors="coerce")
    valid = certificate_date.between(pd.Timestamp("1900-01-01"), pd.Timestamp(cutoff))
    valid &= limit.between(5, 85)
    work = speeds.loc[valid].to_crs(4326).copy()
    work["certified_speed_limit"] = limit.loc[valid].to_numpy()
    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    joined = gpd.sjoin(work, grid[["segment_id", "geometry"]], predicate="intersects")
    aggregate = joined.groupby("segment_id").agg(
        certified_speed_mean=("certified_speed_limit", "mean"),
        certified_speed_min=("certified_speed_limit", "min"),
        certified_speed_max=("certified_speed_limit", "max"),
        certified_speed_record_count=("certified_speed_limit", "size"),
    )
    aggregate["certified_speed_range"] = (
        aggregate["certified_speed_max"] - aggregate["certified_speed_min"]
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    result["has_precutoff_speed_certificate"] = (
        result["certified_speed_record_count"].notna().astype(int)
    )
    feature_columns = [column for column in result if column != "segment_id"]
    result[feature_columns] = result[feature_columns].fillna(0.0)
    return result


def build_road_grid_static_features(
    roads: gpd.GeoDataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate fully covered geometry and topology features by road cell."""
    required = {
        "AOTCLASS",
        "FUNCL",
        "NHS",
        "SPEEDLIMIT",
        "StartNodeI",
        "EndNodeID",
        "geometry",
    }
    missing = required.difference(roads.columns)
    if missing:
        raise ValueError(f"Missing road columns: {sorted(missing)}")
    work = roads.to_crs(4326).reset_index(names="road_index")

    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    pairs = gpd.sjoin(
        work,
        grid[["segment_id", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    clipped = shapely.intersection(
        pairs.geometry.array, grid.geometry.iloc[pairs["index_right"]].array
    )
    projected = gpd.GeoSeries(clipped, crs=4326).to_crs(32145)
    pairs["road_length_km"] = projected.length.to_numpy() / 1_000

    def curvature_metrics(geometry: object) -> tuple[float, float]:
        lines = list(geometry.geoms) if geometry.geom_type == "MultiLineString" else [geometry]
        total_length = 0.0
        total_chord = 0.0
        total_turn = 0.0
        for line in lines:
            coordinates = np.asarray(line.coords)
            if len(coordinates) < 2:
                continue
            deltas = np.diff(coordinates[:, :2], axis=0)
            lengths = np.linalg.norm(deltas, axis=1)
            total_length += float(lengths.sum())
            total_chord += float(np.linalg.norm(coordinates[-1, :2] - coordinates[0, :2]))
            if len(deltas) > 1:
                headings = np.arctan2(deltas[:, 1], deltas[:, 0])
                turns = np.diff(headings)
                turns = (turns + np.pi) % (2 * np.pi) - np.pi
                total_turn += float(np.abs(turns).sum())
        sinuosity = total_length / max(total_chord, 1.0)
        turn_per_km = total_turn / max(total_length / 1_000, 0.001)
        return min(sinuosity, 20.0), min(turn_per_km, 100.0)

    curve_metrics = [curvature_metrics(geometry) for geometry in projected]
    pairs["road_sinuosity"] = [item[0] for item in curve_metrics]
    pairs["turn_radians_per_km"] = [item[1] for item in curve_metrics]
    pairs["turn_radians_contribution"] = (
        pairs["turn_radians_per_km"] * pairs["road_length_km"]
    )
    pairs["sinuosity_length_contribution"] = (
        pairs["road_sinuosity"] * pairs["road_length_km"]
    )
    pairs["curved_road_length_km"] = pairs["road_length_km"].where(
        pairs["turn_radians_per_km"].ge(1.0), 0.0
    )
    road_class = pd.to_numeric(pairs["AOTCLASS"], errors="coerce")
    pairs["is_state_system"] = road_class.le(4).fillna(False).astype(float)
    functional_class = pd.to_numeric(pairs["FUNCL"], errors="coerce").fillna(0).astype(int)
    speed_limit = pd.to_numeric(pairs["SPEEDLIMIT"], errors="coerce").fillna(0.0)
    nhs_code = pd.to_numeric(pairs["NHS"], errors="coerce").fillna(0)
    default_numeric = pd.Series(0, index=pairs.index)
    surface_type = pd.to_numeric(
        pairs.get("SURFACETYP", default_numeric), errors="coerce"
    ).fillna(0).astype(int)
    urban_code = pd.to_numeric(
        pairs.get("Urban_Code", default_numeric), errors="coerce"
    ).fillna(99999).astype(int)
    truck_route = pd.to_numeric(
        pairs.get("TRUCKROUTE", default_numeric), errors="coerce"
    ).fillna(0)
    pairs["funcl_unclassified"] = functional_class.eq(0).astype(float)
    pairs["funcl_1_2"] = functional_class.isin([1, 2]).astype(float)
    pairs["funcl_3_4"] = functional_class.isin([3, 4]).astype(float)
    pairs["nhs_road"] = nhs_code.gt(0).astype(float)
    pairs["speed_limit_known"] = speed_limit.gt(0).astype(float)
    pairs["speed_limit_value"] = speed_limit
    pairs["is_one_way"] = (
        pairs.get("ONEWAY", pd.Series("N", index=pairs.index))
        .astype(str)
        .str.upper()
        .eq("Y")
        .astype(float)
    )
    pairs["is_urban"] = (~urban_code.isin([99998, 99999, 0])).astype(float)
    pairs["is_truck_route"] = truck_route.gt(0).astype(float)
    for code in (1, 2, 3, 5, 6, 9):
        pairs[f"surface_type_{code}"] = surface_type.eq(code).astype(float)
    aggregate = pairs.groupby("segment_id").agg(
        road_length_km=("road_length_km", "sum"),
        road_piece_count=("road_index", "nunique"),
        state_road_fraction=("is_state_system", "mean"),
        road_sinuosity_max=("road_sinuosity", "max"),
        turn_radians_per_km_mean=("turn_radians_per_km", "mean"),
        turn_radians_per_km_max=("turn_radians_per_km", "max"),
        turn_radians_total=("turn_radians_contribution", "sum"),
        sinuosity_length_total=("sinuosity_length_contribution", "sum"),
        curved_road_length_km=("curved_road_length_km", "sum"),
        funcl_unclassified_fraction=("funcl_unclassified", "mean"),
        funcl_1_2_fraction=("funcl_1_2", "mean"),
        funcl_3_4_fraction=("funcl_3_4", "mean"),
        nhs_road_fraction=("nhs_road", "mean"),
        speed_limit_known_fraction=("speed_limit_known", "mean"),
        speed_limit_max=("speed_limit_value", "max"),
        one_way_fraction=("is_one_way", "mean"),
        urban_road_fraction=("is_urban", "mean"),
        truck_route_fraction=("is_truck_route", "mean"),
        surface_type_1_fraction=("surface_type_1", "mean"),
        surface_type_2_fraction=("surface_type_2", "mean"),
        surface_type_3_fraction=("surface_type_3", "mean"),
        surface_type_5_fraction=("surface_type_5", "mean"),
        surface_type_6_fraction=("surface_type_6", "mean"),
        surface_type_9_fraction=("surface_type_9", "mean"),
    )

    starts = pd.DataFrame(
        {
            "node": work["StartNodeI"],
            "longitude": [geometry.coords[0][0] for geometry in work.geometry],
            "latitude": [geometry.coords[0][1] for geometry in work.geometry],
        }
    )
    ends = pd.DataFrame(
        {
            "node": work["EndNodeID"],
            "longitude": [geometry.coords[-1][0] for geometry in work.geometry],
            "latitude": [geometry.coords[-1][1] for geometry in work.geometry],
        }
    )
    nodes = pd.concat([starts, ends], ignore_index=True)
    degree = nodes.groupby("node").size()
    intersections = nodes.loc[nodes["node"].map(degree).ge(3)].drop_duplicates("node")
    intersection_points = gpd.GeoDataFrame(
        intersections,
        geometry=gpd.points_from_xy(
            intersections["longitude"], intersections["latitude"]
        ),
        crs=4326,
    )
    joined_nodes = gpd.sjoin(
        intersection_points,
        grid[["segment_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    intersection_count = joined_nodes.groupby("segment_id").size()
    aggregate["intersection_count"] = intersection_count
    aggregate["turn_radians_per_km_weighted"] = (
        aggregate["turn_radians_total"] / aggregate["road_length_km"].clip(lower=1e-9)
    )
    aggregate["road_sinuosity_weighted"] = (
        aggregate["sinuosity_length_total"] / aggregate["road_length_km"].clip(lower=1e-9)
    )
    aggregate["curved_road_fraction"] = (
        aggregate["curved_road_length_km"] / aggregate["road_length_km"].clip(lower=1e-9)
    )

    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    fill_zero = [
        "road_length_km",
        "road_piece_count",
        "state_road_fraction",
        "intersection_count",
        "funcl_unclassified_fraction",
        "funcl_1_2_fraction",
        "funcl_3_4_fraction",
        "nhs_road_fraction",
        "speed_limit_known_fraction",
        "speed_limit_max",
    ]
    result[fill_zero] = result[fill_zero].fillna(0.0)
    return result


def build_grid_aadt_features(
    aadt_links: gpd.GeoDataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Build full-universe measured traffic-exposure indices.

    Zero means that no official AADT link intersects the cell; it is not an
    imputed road-level traffic count. ``aadt_exposure_km`` is the sum of AADT
    multiplied by clipped link length in kilometres.
    """
    required = {"AADT", "geometry"}
    missing = required.difference(aadt_links.columns)
    if missing:
        raise ValueError(f"Missing AADT columns: {sorted(missing)}")
    links = aadt_links.to_crs(4326).reset_index(names="aadt_index")
    links["AADT"] = pd.to_numeric(links["AADT"], errors="coerce")
    links = links.dropna(subset=["AADT", "geometry"])

    cells = universe[["segment_id", "grid_row", "grid_col"]].copy()
    cells["geometry"] = [
        box(
            GRID_ORIGIN_LON + col * GRID_CELL_LON,
            GRID_ORIGIN_LAT + row * GRID_CELL_LAT,
            GRID_ORIGIN_LON + (col + 1) * GRID_CELL_LON,
            GRID_ORIGIN_LAT + (row + 1) * GRID_CELL_LAT,
        )
        for row, col in zip(cells["grid_row"], cells["grid_col"], strict=True)
    ]
    grid = gpd.GeoDataFrame(cells, geometry="geometry", crs=4326)
    pairs = gpd.sjoin(
        links,
        grid[["segment_id", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    clipped = shapely.intersection(
        pairs.geometry.array, grid.geometry.iloc[pairs["index_right"]].array
    )
    pairs["aadt_link_km"] = (
        gpd.GeoSeries(clipped, crs=4326).to_crs(32145).length.to_numpy() / 1_000
    )
    pairs["aadt_exposure_km"] = pairs["AADT"] * pairs["aadt_link_km"]
    aggregate = pairs.groupby("segment_id").agg(
        aadt_exposure_km=("aadt_exposure_km", "sum"),
        aadt_max=("AADT", "max"),
        aadt_link_km=("aadt_link_km", "sum"),
    )
    result = universe[["segment_id"]].merge(
        aggregate.reset_index(), on="segment_id", how="left", validate="one_to_one"
    )
    measured = result["aadt_exposure_km"].notna()
    result[["aadt_exposure_km", "aadt_max", "aadt_link_km"]] = result[
        ["aadt_exposure_km", "aadt_max", "aadt_link_km"]
    ].fillna(0.0)
    result["has_measured_aadt_link"] = measured.astype(int)
    result["log1p_aadt_exposure_km"] = np.log1p(result["aadt_exposure_km"])
    return result


def build_grid_historical_aadt_panel(
    aadt_links: gpd.GeoDataFrame,
    universe: pd.DataFrame,
    years: tuple[int, ...],
) -> pd.DataFrame:
    """Build year-specific grid exposure from the official historical AADT panel."""
    if not years:
        raise ValueError("At least one AADT year is required")
    parts = []
    for year in years:
        source_column = f"AADT{year}"
        if source_column not in aadt_links:
            raise ValueError(f"Missing historical AADT column: {source_column}")
        links = aadt_links[[source_column, "geometry"]].rename(
            columns={source_column: "AADT"}
        )
        features = build_grid_aadt_features(links, universe)[
            ["segment_id", "log1p_aadt_exposure_km", "has_measured_aadt_link"]
        ]
        features["aadt_exposure_year"] = year
        parts.append(features)
    panel = pd.concat(parts, ignore_index=True).sort_values(
        ["segment_id", "aadt_exposure_year"]
    )
    grouped = panel.groupby("segment_id", sort=False)["log1p_aadt_exposure_km"]
    panel["aadt_log_change_3y"] = (
        panel["log1p_aadt_exposure_km"] - grouped.shift(3)
    ).fillna(0.0)
    rolling = grouped.rolling(3, min_periods=1)
    panel["aadt_log_mean_3y"] = rolling.mean().reset_index(level=0, drop=True)
    panel["aadt_log_range_3y"] = (
        rolling.max().reset_index(level=0, drop=True)
        - rolling.min().reset_index(level=0, drop=True)
    )
    return panel.reset_index(drop=True)


def generate_universe_windows(
    crashes: pd.DataFrame,
    universe: pd.DataFrame,
    split_start: pd.Timestamp,
    split_end: pd.Timestamp,
    window_days: int = 30,
    step_days: int = 7,
) -> pd.DataFrame:
    """Generate labels for a fixed universe without outcome-based row selection."""
    required = {"event_date", "segment_id", "severity_class"}
    missing = required.difference(crashes.columns)
    if missing:
        raise ValueError(f"Missing crash columns: {sorted(missing)}")
    if universe["segment_id"].duplicated().any():
        raise ValueError("Universe segment_id values must be unique")

    starts = pd.date_range(
        pd.Timestamp(split_start),
        pd.Timestamp(split_end) - pd.Timedelta(days=window_days),
        freq=f"{step_days}D",
    )
    segment_ids = universe["segment_id"].astype(str).to_numpy()
    n_windows, n_segments = len(starts), len(segment_ids)
    shape = (n_windows, n_segments)
    fatal = np.zeros(shape, dtype=np.int16)
    injury = np.zeros(shape, dtype=np.int16)
    pdo = np.zeros(shape, dtype=np.int16)

    segment_index = pd.Series(np.arange(n_segments), index=segment_ids)
    events = crashes.loc[crashes["segment_id"].isin(segment_index.index)].copy()
    events["event_date"] = pd.to_datetime(events["event_date"])

    for window_index, start in enumerate(starts):
        end = start + pd.Timedelta(days=window_days)
        inside = events.loc[
            events["event_date"].ge(start) & events["event_date"].lt(end),
            ["segment_id", "severity_class"],
        ]
        if inside.empty:
            continue
        counts = inside.groupby(["segment_id", "severity_class"]).size().unstack(fill_value=0)
        columns = {"fatal": fatal, "injury": injury, "pdo": pdo}
        indices = segment_index.loc[counts.index].to_numpy()
        for severity, target in columns.items():
            if severity in counts:
                target[window_index, indices] = counts[severity].to_numpy(dtype=np.int16)

    fatal_flat = fatal.ravel()
    injury_flat = injury.ravel()
    pdo_flat = pdo.ravel()
    return pd.DataFrame(
        {
            "segment_id": np.tile(segment_ids, n_windows),
            "segment_type": "road_grid",
            "window_start": np.repeat(starts.to_numpy(), n_segments),
            "window_end": np.repeat(
                (starts + pd.Timedelta(days=window_days)).to_numpy(), n_segments
            ),
            "label": ((fatal_flat + injury_flat) > 0).astype(np.int8),
            "has_fatal": (fatal_flat > 0).astype(np.int8),
            "has_injury": (injury_flat > 0).astype(np.int8),
            "fatal_count": fatal_flat,
            "injury_count": injury_flat,
            "pdo_count": pdo_flat,
            "total_crashes": fatal_flat + injury_flat + pdo_flat,
        }
    )
