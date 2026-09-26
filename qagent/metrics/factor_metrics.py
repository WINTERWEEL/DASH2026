

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from qagent.metrics.metric_schema import round_metric_value


def weighted_correlation(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:

    x_norm = np.dot(x * x, w)
    y_norm = np.dot(y * y, w)
    if x_norm <= 0 or y_norm <= 0:
        return np.nan
    return float(np.dot(x * y, w) / np.sqrt(x_norm) / np.sqrt(y_norm))


def weighted_ic(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:

    total_weight = np.nansum(w)
    if total_weight <= 0:
        return np.nan
    x = x - np.nansum(x * w) / total_weight
    y = y - np.nansum(y * w) / total_weight
    return weighted_correlation(x, y, w)


def calc_factor_ic(
    factor: pd.Series,
    y: pd.Series,
    w: pd.Series,
    method: str = "pearson",
    min_n: int = 10,
) -> float:

    if method not in {"pearson", "spearman"}:
        raise ValueError(f"Unsupported method: {method}. Use 'pearson' or 'spearman'.")

    df = pd.concat({"factor": factor, "y": y, "w": w}, axis=1).dropna(
        subset=["factor", "y", "w"]
    )
    df = df[df["w"] > 0]
    if df.empty:
        return np.nan

    daily_ics = []
    for _, group in df.groupby(level=0):
        if len(group) < min_n:
            continue
        x = group["factor"].astype(float).to_numpy()
        target = group["y"].astype(float).to_numpy()
        weights = group["w"].astype(float).to_numpy()
        if method == "spearman":
            x = pd.Series(x).rank(method="average").to_numpy()
            target = pd.Series(target).rank(method="average").to_numpy()
        if np.dot(x * x, weights) <= 0 or np.dot(target * target, weights) <= 0:
            continue
        daily_ics.append(weighted_ic(x, target, weights))

    if not daily_ics:
        return np.nan
    rounded = round_metric_value(np.nanmean(daily_ics))
    return np.nan if rounded is None else rounded


def align_factor_to_label(factor: pd.Series, lag: int) -> pd.Series:

    if not isinstance(factor, pd.Series):
        raise TypeError(f"factor must be a pandas Series, got {type(factor)}")
    if not isinstance(lag, int) or isinstance(lag, bool) or lag < 0:
        raise ValueError(f"lag must be a non-negative integer, got {lag!r}")
    if lag == 0:
        return factor.copy()
    if not isinstance(factor.index, pd.MultiIndex) or factor.index.nlevels < 2:
        raise ValueError("factor must use a MultiIndex with date and stock levels")

    stock_level: Any = "stock_code" if "stock_code" in factor.index.names else 1
    ordered = factor.sort_index()
    aligned = ordered.groupby(level=stock_level, sort=False).shift(lag)
    aligned = aligned.reindex(factor.index)
    aligned.name = factor.name
    return aligned


def max_centroid_correlation(
    factor: pd.Series,
    cluster_centroids: Dict[int, pd.Series],
    w: pd.Series,
    method: str = "pearson",
) -> Tuple[float, Optional[int]]:

    if not cluster_centroids:
        return np.nan, None

    def _calc_one(item):
        cluster_id, centroid = item
        aligned = pd.concat({"factor": factor, "centroid": centroid, "w": w}, axis=1).dropna()
        if aligned.empty:
            return np.nan, cluster_id
        corr = calc_factor_ic(
            aligned["factor"],
            aligned["centroid"],
            aligned["w"],
            method=method,
        )
        return corr, cluster_id

    max_corr = 0.0
    max_cluster_id = None
    with ThreadPoolExecutor(max_workers=min(32, len(cluster_centroids))) as executor:
        for corr, cluster_id in executor.map(_calc_one, cluster_centroids.items()):
            if np.isnan(corr):
                continue
            if max_cluster_id is None or abs(corr) > abs(max_corr):
                max_corr = corr
                max_cluster_id = cluster_id
    return max_corr, max_cluster_id



cor = weighted_correlation
ic = weighted_ic
calc_ic = calc_factor_ic
calc_max_corr_parallel = max_centroid_correlation


__all__ = [
    "align_factor_to_label",
    "calc_factor_ic",
    "max_centroid_correlation",
    "weighted_correlation",
    "weighted_ic",
]
