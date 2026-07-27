"""Diagnose OR policies between saved validation scores using a 2-D rank grid."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.features.road_grid_universe import (
    assign_road_grid_segments,
    build_road_grid_universe,
    generate_universe_windows,
)


ROOT = Path(__file__).resolve().parents[2]
SCORE_ITERATIONS = (67, 68, 69, 70)
N_BINS = 500
RUN_TRIPLES = False


def main() -> None:
    roads = gpd.read_file(ROOT / "data/raw/vtrans_centerline/Trans_RDS.shp")
    universe = build_road_grid_universe(roads)
    crashes = assign_road_grid_segments(
        pd.read_parquet(ROOT / "data/splits/val.parquet"), universe
    )
    val = generate_universe_windows(
        crashes, universe, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
    )
    keys = val[["window_start", "segment_id", "label", "has_fatal"]]
    scores: dict[int, np.ndarray] = {}
    for iteration in SCORE_ITERATIONS:
        path = ROOT / f"experiments/iter_{iteration:03d}/val_scores.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            merged = keys.merge(
                frame, on=["window_start", "segment_id"], validate="one_to_one"
            )
            scores[iteration] = merged["score"].to_numpy()

    y = keys["label"].to_numpy(dtype=np.int8)
    fatal = keys["has_fatal"].to_numpy(dtype=np.int8)
    total_positive = int(y.sum())
    total_fatal = int(fatal.sum())
    n = len(keys)
    for left, right in combinations(scores, 2):
        # Equal-frequency ranks retain far more resolution in the selected tail.
        left_bin = pd.qcut(scores[left], N_BINS, labels=False, duplicates="drop")
        right_bin = pd.qcut(scores[right], N_BINS, labels=False, duplicates="drop")
        nl = int(np.max(left_bin)) + 1
        nr = int(np.max(right_bin)) + 1
        flat = np.asarray(left_bin) * nr + np.asarray(right_bin)
        count = np.bincount(flat, minlength=nl * nr).reshape(nl, nr)
        positive = np.bincount(flat, weights=y, minlength=nl * nr).reshape(nl, nr)
        deaths = np.bincount(flat, weights=fatal, minlength=nl * nr).reshape(nl, nr)
        # OR selection is complement of rows below both thresholds.
        below_count = count.cumsum(0).cumsum(1)
        below_positive = positive.cumsum(0).cumsum(1)
        below_deaths = deaths.cumsum(0).cumsum(1)
        selected = n - below_count
        true_positive = total_positive - below_positive
        fatal_positive = total_fatal - below_deaths
        precision = np.divide(
            true_positive, selected, out=np.zeros_like(true_positive), where=selected > 0
        )
        recall = fatal_positive / total_fatal
        flag_rate = selected / n
        feasible = (precision >= 0.05) & (recall >= 0.50) & (flag_rate <= 0.30)
        valid = (precision >= 0.05) & (flag_rate <= 0.30)
        if feasible.any():
            index = np.unravel_index(np.argmax(np.where(feasible, recall, -1)), recall.shape)
            status = "FEASIBLE"
        elif valid.any():
            index = np.unravel_index(np.argmax(np.where(valid, recall, -1)), recall.shape)
            status = "best-valid"
        else:
            print(left, right, "no precision/budget point")
            continue
        print(
            left,
            right,
            status,
            "bins",
            index,
            "fatal_recall",
            float(recall[index]),
            "precision",
            float(precision[index]),
            "flag_rate",
            float(flag_rate[index]),
        )
        selected_and = count[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
        positive_and = positive[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
        fatal_and = deaths[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
        precision_and = np.divide(
            positive_and,
            selected_and,
            out=np.zeros_like(positive_and),
            where=selected_and > 0,
        )
        recall_and = fatal_and / total_fatal
        flag_and = selected_and / n
        valid_and = (precision_and >= 0.05) & (flag_and <= 0.30)
        if valid_and.any():
            and_index = np.unravel_index(
                np.argmax(np.where(valid_and, recall_and, -1)), recall_and.shape
            )
            print(
                "AND", left, right,
                "FEASIBLE" if recall_and[and_index] >= 0.50 else "best-valid",
                "bins", and_index,
                "fatal_recall", float(recall_and[and_index]),
                "precision", float(precision_and[and_index]),
                "flag_rate", float(flag_and[and_index]),
            )

    from src.evaluation.constrained import find_best_operating_point

    for left, right in combinations(scores, 2):
        left_rank = pd.Series(scores[left]).rank(pct=True).to_numpy()
        right_rank = pd.Series(scores[right]).rank(pct=True).to_numpy()
        for weight in np.linspace(0.0, 1.0, 21):
            blend = weight * left_rank + (1.0 - weight) * right_rank
            point = find_best_operating_point(
                y, blend, fatal, keys["label"].to_numpy() - fatal, fatal_recall_floor=0.0
            )
            if point is not None and point.recall_fatal >= 0.48:
                print("BLEND", left, right, weight, point.to_dict())

    if not RUN_TRIPLES:
        return
    triple_bins = 100
    for first, second, third in combinations(scores, 3):
        bins = [
            np.asarray(pd.qcut(scores[item], triple_bins, labels=False, duplicates="drop"))
            for item in (first, second, third)
        ]
        shapes = tuple(int(item.max()) + 1 for item in bins)
        flat = (bins[0] * shapes[1] + bins[1]) * shapes[2] + bins[2]
        size = int(np.prod(shapes))
        count = np.bincount(flat, minlength=size).reshape(shapes)
        positive = np.bincount(flat, weights=y, minlength=size).reshape(shapes)
        deaths = np.bincount(flat, weights=fatal, minlength=size).reshape(shapes)
        below_count = count.cumsum(0).cumsum(1).cumsum(2)
        below_positive = positive.cumsum(0).cumsum(1).cumsum(2)
        below_deaths = deaths.cumsum(0).cumsum(1).cumsum(2)
        selected = n - below_count
        true_positive = total_positive - below_positive
        fatal_positive = total_fatal - below_deaths
        precision = np.divide(
            true_positive, selected, out=np.zeros_like(true_positive), where=selected > 0
        )
        recall = fatal_positive / total_fatal
        flag_rate = selected / n
        feasible = (precision >= 0.05) & (recall >= 0.50) & (flag_rate <= 0.30)
        valid = (precision >= 0.05) & (flag_rate <= 0.30)
        if not valid.any():
            continue
        index = np.unravel_index(np.argmax(np.where(valid, recall, -1)), recall.shape)
        print(
            "TRIPLE",
            first,
            second,
            third,
            "FEASIBLE" if feasible.any() else "best-valid",
            "bins",
            index,
            "fatal_recall",
            float(recall[index]),
            "precision",
            float(precision[index]),
            "flag_rate",
            float(flag_rate[index]),
        )


if __name__ == "__main__":
    main()
