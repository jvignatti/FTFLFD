"""Iteration 020: LightGBM interactions over baseline plus AADT exposure."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from xgboost import XGBClassifier

from src.evaluation.constrained import find_best_operating_point, moving_block_bootstrap_ci
from src.features.baseline_features import (
    CRASH_PROFILE_COLUMNS,
    FEATURE_COLUMNS,
    add_calendar_features,
    add_extended_calendar_features,
    compute_expanding_segment_rates,
    compute_expanding_crash_profile,
    compute_rolling_segment_counts,
    compute_expanding_spatial_kde,
    compute_segment_rates,
)
from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_grid_aran_features,
    build_grid_curve_inventory_features,
    build_grid_vertical_curve_features,
    build_grid_intersection_inventory_features,
    build_grid_traffic_research_features,
    build_grid_dominant_corridors,
    build_grid_census_density_features,
    build_grid_hcl_features,
    build_grid_road_width_features,
    build_grid_certified_speed_features,
    build_grid_aadt_features,
    build_grid_historical_aadt_panel,
    build_road_grid_static_features,
    build_road_grid_universe,
    expand_crashes_to_neighbor_segments,
    generate_universe_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ROAD_PATH = REPO_ROOT / "data" / "raw" / "vtrans_centerline" / "Trans_RDS.shp"
ROAD_FEATURE_SOURCE = "current"
AADT_PATH = REPO_ROOT / "data" / "raw" / "vtrans_aadt_geometry.gpkg"
AADT_SOURCE = "current_2024"
TEMPORAL_AADT = False
AADT_PANEL_START_YEAR = 2009
AADT_TREND_FEATURES: list[str] = []
ARAN_PATH = REPO_ROOT / "data" / "raw" / "vtrans_aran_2015.gpkg"
HCL_PATH = REPO_ROOT / "data" / "raw" / "vtrans_hcl_2012_2016.gpkg"
ROAD_WIDTH_PATH = REPO_ROOT / "data" / "raw" / "vtrans_road_width.gpkg"
SPEED_LIMIT_PATH = REPO_ROOT / "data" / "raw" / "vtrans_speed_limits.gpkg"
CENSUS_DENSITY_PATH = (
    REPO_ROOT / "data" / "raw" / "vermont_census2010_tract_density.gpkg"
)
TERRAIN_PATH = REPO_ROOT / "data" / "raw" / "usgs_terrain_grid.parquet"
GAP_FOREST_PATH = REPO_ROOT / "data" / "raw" / "usgs_gap_forest_grid.parquet"
CURVE_INVENTORY_PATH = (
    REPO_ROOT
    / "data"
    / "raw"
    / "vtrans_curves_2017"
    / "Curves_ARNOLD_2017_09.gdb"
)
ROADWAY_INVENTORY_PATH = (
    REPO_ROOT
    / "data"
    / "raw"
    / "vtrans_roadway_inventory_2018"
    / "RoadwayInventoryData.gdb"
)
INTERSECTION_INVENTORY_PATH = (
    REPO_ROOT
    / "data"
    / "raw"
    / "vtrans_intersections_2018"
    / "Intersections"
    / "VTransIntersectionData_2018_03_15.gdb"
)
VTRANS_DATA_PATH = (
    REPO_ROOT
    / "data"
    / "raw"
    / "vtrans_intersections_2018"
    / "Intersections"
    / "VTransData.gdb"
)
OUTPUT_DIR = REPO_ROOT / "experiments" / "iter_020"
ITERATION = 20
PARENT_ITERATION = 18
SINGLE_CHANGE = "AADT logistic -> LightGBM nonlinear model"
TARGET_COLUMN = "label"
FATAL_WEIGHT_MULTIPLIER = 1.0
N_ESTIMATORS = 300
NUM_LEAVES = 31
MIN_CHILD_SAMPLES = 500
TWO_STAGE_SEVERITY = False
MODEL_KIND = "lightgbm"
BOOSTING_TYPE = "gbdt"
SEVERITY_TARGET_BONUS = 4.0
POISSON_FATAL_WEIGHT = 25.0
POISSON_TARGET_KIND = "severity"
RANK_FATAL_GAIN = 5
RANK_QUERY_PARTITIONS = 3
RANK_TRUNCATION_LEVEL = 3_000
POSITIVE_CLASS_WEIGHT: float | None = None
MONTHLY_HISTORY = False
NEIGHBOR_RADIUS = 0
ROLLING_HISTORY = False
CRASH_PROFILE_HISTORY = False
ROLLING_FEATURES = [
    f"recent_{days}d_{severity}_count"
    for days in (30, 90, 365)
    for severity in ("all", "injury", "pdo")
]
NEIGHBOR_FEATURES = [
    "neighbor_crash_rate",
    "neighbor_fatal_rate",
    "neighbor_injury_rate",
    "neighbor_pdo_rate",
]
EXTENDED_CALENDAR = False
EXTENDED_CALENDAR_FEATURES = [
    "day_of_year_sin",
    "day_of_year_cos",
    "iso_week",
    "contains_major_travel_holiday",
]
MONTHLY_FEATURES = [
    "segment_month_crash_rate",
    "segment_month_fatal_rate",
    "segment_month_injury_rate",
    "segment_month_pdo_rate",
]
RANDOM_SEED = 42
EXPOSURE_FEATURES = ["log1p_aadt_exposure_km", "has_measured_aadt_link"]
EXTRA_STATIC_FEATURES: list[str] = []
SPATIAL_FEATURES: list[str] = []
ARAN_FEATURES: list[str] = []
HCL_FEATURES: list[str] = []
ROAD_WIDTH_FEATURES: list[str] = []
CERTIFIED_SPEED_FEATURES: list[str] = []
CURVE_INVENTORY_FEATURES: list[str] = []
VERTICAL_CURVE_FEATURES: list[str] = []
INTERSECTION_INVENTORY_FEATURES: list[str] = []
TRAFFIC_RESEARCH_FEATURES: list[str] = []
CENSUS_DENSITY_FEATURES: list[str] = []
TERRAIN_FEATURES: list[str] = []
GAP_FOREST_FEATURES: list[str] = []
CORRIDOR_HISTORY = False
CORRIDOR_ID_COLUMN = "corridor_id"
CORRIDOR_FEATURES = [
    "corridor_crash_rate",
    "corridor_fatal_rate",
    "corridor_injury_rate",
    "corridor_pdo_rate",
    "corridor_dominance",
]
SPATIAL_KDE = False
SPATIAL_KDE_FEATURES = [
    "fatal_kde_sigma_1.5",
    "fatal_kde_sigma_3",
    "fatal_kde_sigma_6",
    "all_kde_sigma_3",
]
TRAIN_ROW_START: pd.Timestamp | None = None
TRAIN_WINDOW_STRIDE = 1
ALL_FEATURES = (
    FEATURE_COLUMNS
    + EXPOSURE_FEATURES
    + EXTRA_STATIC_FEATURES
    + SPATIAL_FEATURES
    + ARAN_FEATURES
    + HCL_FEATURES
    + ROAD_WIDTH_FEATURES
    + CERTIFIED_SPEED_FEATURES
    + CURVE_INVENTORY_FEATURES
    + VERTICAL_CURVE_FEATURES
    + INTERSECTION_INVENTORY_FEATURES
    + TRAFFIC_RESEARCH_FEATURES
    + AADT_TREND_FEATURES
    + CENSUS_DENSITY_FEATURES
    + TERRAIN_FEATURES
    + GAP_FOREST_FEATURES
)


def main() -> None:
    started = time.perf_counter()
    roads = gpd.read_file(ROAD_PATH)
    universe = build_road_grid_universe(roads)
    feature_roads = roads
    if ROAD_FEATURE_SOURCE == "historical_2018":
        feature_roads = gpd.read_file(
            INTERSECTION_INVENTORY_PATH, layer="rdsmall"
        ).explode(ignore_index=True)
        feature_roads = feature_roads.rename(
            columns={"StartNodeID": "StartNodeI", "SURFACETYPE": "SURFACETYP"}
        )
    elif ROAD_FEATURE_SOURCE != "current":
        raise ValueError(f"Unknown ROAD_FEATURE_SOURCE: {ROAD_FEATURE_SOURCE}")
    historical_aadt: gpd.GeoDataFrame | None = None
    if AADT_SOURCE == "historical_2016":
        historical_aadt = gpd.read_file(
            VTRANS_DATA_PATH, layer="AADT_2016_Updated_JoinOID"
        )
        aadt = historical_aadt.rename(columns={"AADT2016": "AADT"})
    elif AADT_SOURCE == "current_2024":
        aadt = gpd.GeoDataFrame(
            pd.concat(
                [
                    gpd.read_file(AADT_PATH, layer=layer)
                    for layer in ("aadt_limited", "aadt_other")
                ],
                ignore_index=True,
            ),
            crs=4326,
        )
    else:
        raise ValueError(f"Unknown AADT_SOURCE: {AADT_SOURCE}")
    exposure = build_grid_aadt_features(aadt, universe)
    aadt_panel: pd.DataFrame | None = None
    if TEMPORAL_AADT:
        if historical_aadt is None:
            raise ValueError("TEMPORAL_AADT requires AADT_SOURCE='historical_2016'")
        aadt_panel = build_grid_historical_aadt_panel(
            historical_aadt, universe, tuple(range(AADT_PANEL_START_YEAR, 2017))
        )
        exposure = exposure.drop(columns=EXPOSURE_FEATURES)
    if ARAN_FEATURES:
        aran = gpd.read_file(ARAN_PATH, layer="aran_2015")
        exposure = exposure.merge(
            build_grid_aran_features(aran, universe)[["segment_id", *ARAN_FEATURES]],
            on="segment_id",
            validate="one_to_one",
        )
    if HCL_FEATURES:
        hcl_intersections = gpd.read_file(HCL_PATH, layer="hcl_intersections")
        hcl_segments = gpd.read_file(HCL_PATH, layer="hcl_segments")
        exposure = exposure.merge(
            build_grid_hcl_features(hcl_intersections, hcl_segments, universe)[
                ["segment_id", *HCL_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if ROAD_WIDTH_FEATURES:
        road_width = gpd.read_file(ROAD_WIDTH_PATH, layer="road_width")
        exposure = exposure.merge(
            build_grid_road_width_features(road_width, universe)[
                ["segment_id", *ROAD_WIDTH_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if CERTIFIED_SPEED_FEATURES:
        certified_speeds = gpd.read_file(SPEED_LIMIT_PATH, layer="speed_limits")
        exposure = exposure.merge(
            build_grid_certified_speed_features(certified_speeds, universe)[
                ["segment_id", *CERTIFIED_SPEED_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if CURVE_INVENTORY_FEATURES:
        curves = gpd.read_file(CURVE_INVENTORY_PATH)
        exposure = exposure.merge(
            build_grid_curve_inventory_features(curves, universe)[
                ["segment_id", *CURVE_INVENTORY_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if VERTICAL_CURVE_FEATURES:
        vertical_curves = gpd.read_file(
            ROADWAY_INVENTORY_PATH, layer="Curve_Vertical_2012"
        )
        exposure = exposure.merge(
            build_grid_vertical_curve_features(vertical_curves, universe)[
                ["segment_id", *VERTICAL_CURVE_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if INTERSECTION_INVENTORY_FEATURES:
        intersection_nodes = gpd.read_file(
            INTERSECTION_INVENTORY_PATH, layer="Nodes_2018_03_15"
        )
        exposure = exposure.merge(
            build_grid_intersection_inventory_features(intersection_nodes, universe)[
                ["segment_id", *INTERSECTION_INVENTORY_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if TRAFFIC_RESEARCH_FEATURES:
        traffic_research = gpd.read_file(
            VTRANS_DATA_PATH, layer="TrafficResearchIntersection_pts"
        )
        exposure = exposure.merge(
            build_grid_traffic_research_features(traffic_research, universe)[
                ["segment_id", *TRAFFIC_RESEARCH_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if CENSUS_DENSITY_FEATURES:
        census_tracts = gpd.read_file(
            CENSUS_DENSITY_PATH, layer="census2010_tract_density"
        )
        exposure = exposure.merge(
            build_grid_census_density_features(census_tracts, universe)[
                ["segment_id", *CENSUS_DENSITY_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if TERRAIN_FEATURES:
        terrain = pd.read_parquet(TERRAIN_PATH)
        exposure = exposure.merge(
            terrain[["segment_id", *TERRAIN_FEATURES]],
            on="segment_id",
            validate="one_to_one",
        )
    if GAP_FOREST_FEATURES:
        gap_forest = pd.read_parquet(GAP_FOREST_PATH)
        exposure = exposure.merge(
            gap_forest[["segment_id", *GAP_FOREST_FEATURES]],
            on="segment_id",
            validate="one_to_one",
        )
    if SPATIAL_FEATURES:
        exposure = exposure.merge(
            universe[["segment_id", *SPATIAL_FEATURES]],
            on="segment_id",
            validate="one_to_one",
        )
    if EXTRA_STATIC_FEATURES:
        exposure = exposure.merge(
            build_road_grid_static_features(roads, universe)[
                ["segment_id", *EXTRA_STATIC_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    if EXTRA_STATIC_FEATURES and ROAD_FEATURE_SOURCE != "current":
        exposure = exposure.drop(columns=EXTRA_STATIC_FEATURES).merge(
            build_road_grid_static_features(feature_roads, universe)[
                ["segment_id", *EXTRA_STATIC_FEATURES]
            ],
            on="segment_id",
            validate="one_to_one",
        )
    train_crashes = assign_road_grid_segments(pd.read_parquet(SPLITS_DIR / "train.parquet"), universe)
    val_crashes = assign_road_grid_segments(pd.read_parquet(SPLITS_DIR / "val.parquet"), universe)
    train = generate_universe_windows(
        train_crashes, universe, pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31")
    )
    val = generate_universe_windows(
        val_crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )
    if TEMPORAL_AADT:
        assert aadt_panel is not None
        train["aadt_exposure_year"] = (train["window_start"].dt.year - 1).clip(
            upper=2016
        )
        val["aadt_exposure_year"] = (val["window_start"].dt.year - 1).clip(
            upper=2016
        )
        train = train.merge(
            aadt_panel,
            on=["segment_id", "aadt_exposure_year"],
            how="left",
            validate="many_to_one",
        )
        val = val.merge(
            aadt_panel,
            on=["segment_id", "aadt_exposure_year"],
            how="left",
            validate="many_to_one",
        )
    corridor_map: pd.DataFrame | None = None
    corridor_crashes: pd.DataFrame | None = None
    if CORRIDOR_HISTORY:
        corridor_map = build_grid_dominant_corridors(roads, universe)
        if CORRIDOR_ID_COLUMN != "corridor_id":
            corridor_map["corridor_id"] = corridor_map[CORRIDOR_ID_COLUMN]
        corridor_crashes = train_crashes.merge(
            corridor_map[["segment_id", "corridor_id"]],
            on="segment_id",
            how="left",
            validate="many_to_one",
        )
        corridor_crashes["segment_id"] = corridor_crashes["corridor_id"]
        corridor_windows = train[["segment_id", "window_start"]].merge(
            corridor_map[["segment_id", "corridor_id"]],
            on="segment_id",
            how="left",
            validate="many_to_one",
        )
        corridor_windows["segment_id"] = corridor_windows["corridor_id"]
        corridor_rates = compute_expanding_segment_rates(
            corridor_windows, corridor_crashes
        ).rename(columns=dict(zip(FEATURE_COLUMNS[:4], CORRIDOR_FEATURES[:4], strict=True)))
        train[CORRIDOR_FEATURES[:4]] = corridor_rates.to_numpy()
        train = train.merge(
            corridor_map[["segment_id", "corridor_dominance"]],
            on="segment_id",
            how="left",
            validate="many_to_one",
        )
    rates = compute_expanding_segment_rates(train, train_crashes)
    for column in rates:
        train[column] = rates[column].to_numpy()
    if CRASH_PROFILE_HISTORY:
        train_profile = compute_expanding_crash_profile(train, train_crashes)
        train[CRASH_PROFILE_COLUMNS] = train_profile.to_numpy()
    if SPATIAL_KDE:
        train_kde = compute_expanding_spatial_kde(train, train_crashes, universe)
        train[SPATIAL_KDE_FEATURES] = train_kde[SPATIAL_KDE_FEATURES].to_numpy()
        val_kde = compute_expanding_spatial_kde(val, train_crashes, universe)
        val[SPATIAL_KDE_FEATURES] = val_kde[SPATIAL_KDE_FEATURES].to_numpy()
    if ROLLING_HISTORY:
        train_recent = compute_rolling_segment_counts(train, train_crashes)
        validation_history = pd.concat([train_crashes, val_crashes], ignore_index=True)
        val_recent = compute_rolling_segment_counts(val, validation_history)
        train[ROLLING_FEATURES] = train_recent[ROLLING_FEATURES].to_numpy()
        val[ROLLING_FEATURES] = val_recent[ROLLING_FEATURES].to_numpy()
    if NEIGHBOR_RADIUS:
        neighbor_crashes = expand_crashes_to_neighbor_segments(
            train_crashes, universe, radius=NEIGHBOR_RADIUS
        )
        neighbor_rates = compute_expanding_segment_rates(train, neighbor_crashes)
        train[NEIGHBOR_FEATURES] = neighbor_rates.to_numpy()
    if MONTHLY_HISTORY:
        month_train = train[["window_start", "segment_id"]].copy()
        month_train["segment_id"] = (
            month_train["segment_id"]
            + "_M"
            + month_train["window_start"].dt.month.astype(str)
        )
        month_crashes = train_crashes.copy()
        month_crashes["segment_id"] = (
            month_crashes["segment_id"].astype(str)
            + "_M"
            + pd.to_datetime(month_crashes["event_date"]).dt.month.astype(str)
        )
        month_rates = compute_expanding_segment_rates(month_train, month_crashes)
        train[MONTHLY_FEATURES] = month_rates.to_numpy()
    train = train.merge(exposure, on="segment_id", how="left", validate="many_to_one")
    train = add_calendar_features(train)
    if EXTENDED_CALENDAR:
        train = add_extended_calendar_features(train)
    train["segment_type_is_grid"] = 1
    if TRAIN_ROW_START is not None:
        train = train.loc[train["window_start"] >= TRAIN_ROW_START].copy()
    if TRAIN_WINDOW_STRIDE > 1:
        training_starts = np.sort(train["window_start"].unique())[::TRAIN_WINDOW_STRIDE]
        train = train.loc[train["window_start"].isin(training_starts)].copy()
    static = compute_segment_rates(train_crashes).drop(columns="segment_type")
    val = val.merge(static, on="segment_id", how="left", validate="many_to_one")
    if CRASH_PROFILE_HISTORY:
        val_profile = compute_expanding_crash_profile(val, train_crashes)
        val[CRASH_PROFILE_COLUMNS] = val_profile.to_numpy()
    if CORRIDOR_HISTORY:
        assert corridor_map is not None and corridor_crashes is not None
        corridor_static = compute_segment_rates(corridor_crashes).drop(
            columns="segment_type"
        ).rename(
            columns={
                "segment_id": "corridor_id",
                **dict(zip(FEATURE_COLUMNS[:4], CORRIDOR_FEATURES[:4], strict=True)),
            }
        )
        val = val.merge(
            corridor_map, on="segment_id", how="left", validate="many_to_one"
        ).merge(corridor_static, on="corridor_id", how="left", validate="many_to_one")
        val[CORRIDOR_FEATURES] = val[CORRIDOR_FEATURES].fillna(0.0)
    if NEIGHBOR_RADIUS:
        neighbor_static = compute_segment_rates(neighbor_crashes).drop(
            columns="segment_type"
        )
        neighbor_static = neighbor_static.rename(
            columns=dict(zip(FEATURE_COLUMNS[:4], NEIGHBOR_FEATURES, strict=True))
        )
        val = val.merge(neighbor_static, on="segment_id", how="left", validate="many_to_one")
        val[NEIGHBOR_FEATURES] = val[NEIGHBOR_FEATURES].fillna(0.0)
    if MONTHLY_HISTORY:
        val["segment_month_id"] = (
            val["segment_id"] + "_M" + val["window_start"].dt.month.astype(str)
        )
        month_static = compute_segment_rates(month_crashes).drop(columns="segment_type")
        month_static = month_static.rename(
            columns={
                "segment_id": "segment_month_id",
                **dict(zip(FEATURE_COLUMNS[:4], MONTHLY_FEATURES, strict=True)),
            }
        )
        val = val.merge(month_static, on="segment_month_id", how="left", validate="many_to_one")
        val[MONTHLY_FEATURES] = val[MONTHLY_FEATURES].fillna(0.0)
    val = val.merge(exposure, on="segment_id", how="left", validate="many_to_one")
    val[FEATURE_COLUMNS[:4]] = val[FEATURE_COLUMNS[:4]].fillna(0.0)
    val = add_calendar_features(val)
    if EXTENDED_CALENDAR:
        val = add_extended_calendar_features(val)
    val["segment_type_is_grid"] = 1

    model_features = list(ALL_FEATURES)
    if MODEL_KIND == "catboost":
        model_features = ["segment_id", *model_features]
        model = CatBoostClassifier(
            iterations=N_ESTIMATORS,
            depth=8,
            learning_rate=0.05,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=RANDOM_SEED,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
    elif MODEL_KIND == "severity_regression":
        model = LGBMRegressor(
            objective="regression_l2",
            n_estimators=N_ESTIMATORS,
            learning_rate=0.05,
            num_leaves=NUM_LEAVES,
            min_child_samples=MIN_CHILD_SAMPLES,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        )
    elif MODEL_KIND == "poisson_severity":
        model = LGBMRegressor(
            objective="poisson",
            n_estimators=N_ESTIMATORS,
            learning_rate=0.05,
            num_leaves=NUM_LEAVES,
            min_child_samples=MIN_CHILD_SAMPLES,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        )
    elif MODEL_KIND == "xgboost":
        model = XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",
            n_estimators=N_ESTIMATORS,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=10.0,
            reg_lambda=1.0,
            scale_pos_weight=87.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    elif MODEL_KIND == "lambdarank":
        model = LGBMRanker(
            objective="lambdarank",
            label_gain=[0, 1, RANK_FATAL_GAIN],
            lambdarank_truncation_level=RANK_TRUNCATION_LEVEL,
            n_estimators=N_ESTIMATORS,
            learning_rate=0.05,
            num_leaves=NUM_LEAVES,
            min_child_samples=MIN_CHILD_SAMPLES,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        )
    else:
        class_weight: str | dict[int, float] = "balanced"
        if POSITIVE_CLASS_WEIGHT is not None:
            class_weight = {0: 1.0, 1: POSITIVE_CLASS_WEIGHT}
        model = LGBMClassifier(
            objective="binary",
            boosting_type=BOOSTING_TYPE,
            n_estimators=N_ESTIMATORS,
            learning_rate=0.05,
            num_leaves=NUM_LEAVES,
            min_child_samples=MIN_CHILD_SAMPLES,
            reg_lambda=1.0,
            class_weight=class_weight,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        )
    fit_started = time.perf_counter()
    sample_weight = None
    if FATAL_WEIGHT_MULTIPLIER != 1.0:
        sample_weight = 1.0 + train["has_fatal"].to_numpy() * (
            FATAL_WEIGHT_MULTIPLIER - 1.0
        )
    fit_kwargs = {"sample_weight": sample_weight}
    if MODEL_KIND == "catboost":
        fit_kwargs["cat_features"] = [0]
    fit_target = train[TARGET_COLUMN]
    if MODEL_KIND == "fatal_binary":
        fit_target = train["has_fatal"]
    elif MODEL_KIND == "severity_regression":
        fit_target = train["label"] + SEVERITY_TARGET_BONUS * train["has_fatal"]
        sample_weight = 1.0 + 87.0 * train["label"].to_numpy()
        fit_kwargs["sample_weight"] = sample_weight
    elif MODEL_KIND == "poisson_severity":
        if POISSON_TARGET_KIND == "fatal":
            fit_target = train["fatal_count"].astype(float)
        elif POISSON_TARGET_KIND == "severity":
            fit_target = (
                train["injury_count"].astype(float)
                + POISSON_FATAL_WEIGHT * train["fatal_count"].astype(float)
            )
        else:
            raise ValueError(f"Unknown POISSON_TARGET_KIND: {POISSON_TARGET_KIND}")
        fit_kwargs = {}
    elif MODEL_KIND == "lambdarank":
        train["rank_partition"] = (
            pd.util.hash_pandas_object(train["segment_id"], index=False).to_numpy()
            % RANK_QUERY_PARTITIONS
        )
        train = train.sort_values(
            ["window_start", "rank_partition", "segment_id"], kind="mergesort"
        )
        fit_target = train["label"].astype(int) + train["has_fatal"].astype(int)
        fit_kwargs = {
            "group": train.groupby(
                ["window_start", "rank_partition"], sort=False
            ).size().to_numpy(),
        }
    if MODEL_KIND == "conditional_fatal":
        positive_rows = train["label"].eq(1)
        model.fit(
            train.loc[positive_rows, model_features],
            train.loc[positive_rows, "has_fatal"],
        )
    else:
        model.fit(train[model_features], fit_target, **fit_kwargs)
    fit_seconds = time.perf_counter() - fit_started
    if MODEL_KIND in {"severity_regression", "poisson_severity", "lambdarank"}:
        score = model.predict(val[model_features])
    else:
        score = model.predict_proba(val[model_features])[:, 1]
    severity_alphas: dict[str, dict[str, object] | None] = {}
    if TWO_STAGE_SEVERITY:
        positive = train["label"].eq(1)
        severity_model = LGBMClassifier(**model.get_params())
        severity_model.fit(train.loc[positive, ALL_FEATURES], train.loc[positive, "has_fatal"])
        severity_score = severity_model.predict_proba(val[ALL_FEATURES])[:, 1]
        candidates = []
        for alpha in (0.25, 0.5, 1.0, 2.0):
            candidate_score = score * np.power(severity_score, alpha)
            candidate_best = find_best_operating_point(
                val["label"], candidate_score, val["has_fatal"], val["has_injury"]
            )
            candidate_budget = find_best_operating_point(
                val["label"],
                candidate_score,
                val["has_fatal"],
                val["has_injury"],
                fatal_recall_floor=0.0,
            )
            severity_alphas[str(alpha)] = (
                None if candidate_budget is None else candidate_budget.to_dict()
            )
            rank = (
                candidate_best is not None,
                -1.0 if candidate_budget is None else candidate_budget.recall_fatal,
            )
            candidates.append((rank, candidate_score, candidate_best, candidate_budget))
        _, score, best, precision_budget = max(candidates, key=lambda item: item[0])
    else:
        best = find_best_operating_point(
            val["label"], score, val["has_fatal"], val["has_injury"]
        )
        precision_budget = find_best_operating_point(
            val["label"], score, val["has_fatal"], val["has_injury"], fatal_recall_floor=0.0
        )
    intervals = None
    if best is not None:
        frame = val[["window_start", "label", "has_fatal", "has_injury"]].copy()
        frame["score"] = score
        intervals = moving_block_bootstrap_ci(
            frame, threshold=best.threshold, n_resamples=1_000, block_length=5, random_state=RANDOM_SEED
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"window_start": val["window_start"], "segment_id": val["segment_id"], "score": score}).to_parquet(
        OUTPUT_DIR / "val_scores.parquet", index=False
    )
    report = {
        "schema_version": "1.0",
        "iteration": ITERATION,
        "single_change": SINGLE_CHANGE,
        "hyperparameters": model.get_params(),
        "fatal_weight_multiplier": FATAL_WEIGHT_MULTIPLIER,
        "severity_alpha_search": severity_alphas,
        "best_feasible_operating_point": None if best is None else best.to_dict(),
        "best_under_precision_and_budget": None if precision_budget is None else precision_budget.to_dict(),
        "feasible_point_moving_block_bootstrap_95ci": intervals,
        "accepted": best is not None,
        "decision": "retain" if best is not None else "reject",
        "feature_importance": dict(
            zip(model_features, model.feature_importances_.tolist(), strict=True)
        ),
        "runtime_seconds": {"fit": fit_seconds, "total": time.perf_counter() - started},
        "lineage": {"random_seed": RANDOM_SEED, "parent_iteration": PARENT_ITERATION},
        "data_provenance": {
            "aadt_source": AADT_SOURCE,
            "temporal_aadt": TEMPORAL_AADT,
            "aadt_panel_start_year": AADT_PANEL_START_YEAR if TEMPORAL_AADT else None,
            "road_feature_source": ROAD_FEATURE_SOURCE,
            "train_window_stride": TRAIN_WINDOW_STRIDE,
            "poisson_fatal_weight": (
                POISSON_FATAL_WEIGHT if MODEL_KIND == "poisson_severity" else None
            ),
            "poisson_target_kind": (
                POISSON_TARGET_KIND if MODEL_KIND == "poisson_severity" else None
            ),
            "fixed_universe_source": str(ROAD_PATH.relative_to(REPO_ROOT)),
        },
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "requirements_frozen.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
