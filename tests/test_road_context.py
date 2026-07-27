import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

from src.features.road_context import join_crashes_to_nearest_road


def test_nearest_road_join_preserves_rows_and_respects_distance():
    roads = gpd.GeoDataFrame(
        {"FUNCL": [3, 5]},
        geometry=[
            LineString([(500_000, 100_000), (500_000, 100_100)]),
            LineString([(500_100, 100_000), (500_100, 100_100)]),
        ],
        crs="EPSG:32145",
    )
    points_projected = gpd.GeoSeries(
        gpd.points_from_xy([500_010, 500_090, 501_000], [100_050, 100_050, 100_050]),
        crs=roads.crs,
    ).to_crs("EPSG:4326")
    crashes = pd.DataFrame(
        {"longitude": points_projected.x, "latitude": points_projected.y, "value": [1, 2, 3]}
    )

    result = join_crashes_to_nearest_road(crashes, roads, max_distance_meters=50)

    assert len(result) == len(crashes)
    assert result["value"].tolist() == [1, 2, 3]
    assert result["FUNCL"].iloc[:2].tolist() == [3, 5]
    assert pd.isna(result["FUNCL"].iloc[2])
    assert result["road_distance_meters"].iloc[:2].round().tolist() == [10, 10]
