"""Shared data loading and alignment for both experiment backends.

ML models receive flattened lagged features; DL models receive rolling windows.
Keep row alignment, date handling, and output schemas consistent across backends.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .label_boundary import load_label_availability

logger = logging.getLogger(__name__)


@dataclass
class TabularDataset:
    X: pd.DataFrame
    y: pd.Series
    w: pd.Series
    available_on: pd.Series


@dataclass
class WindowDataset:
    x_windows: Dict[str, np.ndarray]
    y: pd.Series
    w: pd.Series
    all_dates: np.ndarray
    feature_cols: List[str]
    window_dates: Dict[str, List[int]]
    available_on: pd.Series


def _normalise_date_index(df: pd.DataFrame) -> pd.DataFrame:
    dates = df.index.get_level_values("date")
    if hasattr(dates, "dt") or np.issubdtype(dates.dtype, np.datetime64):
        int_dates = dates.to_series().dt.strftime("%Y%m%d").astype(int).values
    else:
        int_dates = dates.astype(int).values
    stocks = df.index.get_level_values("stock_code")
    out = df.copy()
    out.index = pd.MultiIndex.from_arrays(
        [int_dates, stocks],
        names=["date", "stock_code"],
    )
    return out


def _align_indices(
    x_frame: pd.DataFrame,
    y_frame: pd.DataFrame,
    w_frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    common = x_frame.index.intersection(y_frame.index).intersection(w_frame.index)
    common = common.sort_values()
    return x_frame.loc[common], y_frame.loc[common], w_frame.loc[common]


def _cross_sectional_standardise(x_frame: pd.DataFrame) -> pd.DataFrame:
    grouped = x_frame.groupby(level="date")
    cs_mean = grouped.transform("mean")
    cs_std = grouped.transform("std")
    cs_std = cs_std.where(cs_std > 1e-8, 1.0)
    out = (x_frame - cs_mean) / cs_std
    return out.clip(-3, 3).fillna(0.0)


def load_aligned_frames(cfg: dict):
    """Load x / y / w parquet files and return aligned frames on a common index."""
    ds_cfg = cfg["dataset"]
    logger.info("Loading x from %s", ds_cfg["x_path"])
    x_raw = _normalise_date_index(pd.read_parquet(ds_cfg["x_path"]))
    y_raw = _normalise_date_index(pd.read_parquet(ds_cfg["y_path"]))
    w_raw = _normalise_date_index(pd.read_parquet(ds_cfg["w_path"]))
    available_on = load_label_availability(ds_cfg, y_raw.index)
    x_raw, y_raw, w_raw = _align_indices(x_raw, y_raw, w_raw)
    logger.info("Aligned rows: %d", len(x_raw))
    x_raw = _cross_sectional_standardise(x_raw)
    logger.info("Cross-sectional standardisation done")
    return x_raw, y_raw, w_raw, available_on.reindex(y_raw.index)


def _flatten_lookback(
    x_frame: pd.DataFrame,
    lookback: int,
    dilation: int = 1,
) -> pd.DataFrame:
    dates_sorted = np.sort(x_frame.index.get_level_values("date").unique())
    date_to_idx = {date_value: i for i, date_value in enumerate(dates_sorted)}
    stock_list = sorted(x_frame.index.get_level_values("stock_code").unique())
    feature_cols = list(x_frame.columns)

    x_by_stock: Dict[str, pd.DataFrame] = {}
    for stock in stock_list:
        x_by_stock[stock] = x_frame.xs(stock, level="stock_code").sort_index()

    new_dates, new_stocks, flat_rows = [], [], []
    for current_date in dates_sorted:
        current_idx = date_to_idx[current_date]
        lag_indices = [current_idx - (j + 1) * dilation for j in range(lookback)]
        if lag_indices[-1] < 0:
            continue
        lag_dates = [dates_sorted[idx] for idx in lag_indices]
        for stock in stock_list:
            stock_frame = x_by_stock[stock]
            if not all(lag_date in stock_frame.index for lag_date in lag_dates):
                continue
            row_parts = [stock_frame.loc[lag_date].values for lag_date in lag_dates]
            flat_rows.append(np.concatenate(row_parts))
            new_dates.append(current_date)
            new_stocks.append(stock)

    col_names = [
        f"{feat}_lag{j + 1}"
        for j in range(lookback)
        for feat in feature_cols
    ]
    return pd.DataFrame(
        np.array(flat_rows, dtype=np.float32),
        index=pd.MultiIndex.from_arrays(
            [new_dates, new_stocks],
            names=["date", "stock_code"],
        ),
        columns=col_names,
    )


def load_tabular_dataset(cfg: dict) -> TabularDataset:
    """Build flattened features for sklearn-like backends."""
    ds_cfg = cfg["dataset"]
    x_raw, y_raw, w_raw, available_on = load_aligned_frames(cfg)
    lookback = ds_cfg.get("lookback_window", 10)
    dilation = ds_cfg.get("dilation", 1)
    logger.info("Flattening lookback=%d dilation=%d", lookback, dilation)
    x_flat = _flatten_lookback(x_raw, lookback=lookback, dilation=dilation)
    common = x_flat.index.intersection(y_raw.index)
    x_flat = x_flat.loc[common]
    y_series = y_raw.loc[common].iloc[:, 0]
    w_series = w_raw.loc[common].iloc[:, 0]
    logger.info("Tabular dataset: %d rows, %d features", len(x_flat), x_flat.shape[1])
    return TabularDataset(X=x_flat, y=y_series, w=w_series,
                          available_on=available_on.reindex(common))


def load_window_dataset(cfg: dict) -> WindowDataset:
    """Build rolling windows for torch-like sequence backends."""
    ds_cfg = cfg["dataset"]
    lookback = ds_cfg.get("lookback_window", 10)
    dilation = ds_cfg.get("dilation", 1)
    x_raw, y_raw, w_raw, available_on = load_aligned_frames(cfg)
    feature_cols = list(x_raw.columns)
    dates_sorted = np.sort(x_raw.index.get_level_values("date").unique())
    date_to_idx = {date_value: i for i, date_value in enumerate(dates_sorted)}
    stock_list = sorted(x_raw.index.get_level_values("stock_code").unique())

    x_windows: Dict[str, np.ndarray] = {}
    window_dates: Dict[str, List[int]] = {}

    for stock in stock_list:
        stock_frame = x_raw.xs(stock, level="stock_code").sort_index()
        stock_dates = stock_frame.index.values
        stock_values = stock_frame.values.astype(np.float32)
        stock_date_set = set(stock_dates)
        windows, aligned_dates = [], []
        for current_date in stock_dates:
            current_idx = date_to_idx[current_date]
            lag_indices = [current_idx - (j + 1) * dilation for j in range(lookback)]
            if lag_indices[-1] < 0:
                continue
            lag_dates = [dates_sorted[idx] for idx in lag_indices]
            if not all(lag_date in stock_date_set for lag_date in lag_dates):
                continue
            window = np.stack(
                [stock_values[np.searchsorted(stock_dates, lag_date)] for lag_date in reversed(lag_dates)]
            )
            windows.append(window)
            aligned_dates.append(current_date)
        if windows:
            x_windows[stock] = np.stack(windows)
            window_dates[stock] = aligned_dates

    valid_pairs = []
    for stock, dates_list in window_dates.items():
        valid_pairs.extend((date_value, stock) for date_value in dates_list)
    valid_index = pd.MultiIndex.from_tuples(valid_pairs, names=["date", "stock_code"]).sort_values()
    common = valid_index.intersection(y_raw.index)
    y_series = y_raw.loc[common].iloc[:, 0]
    w_series = w_raw.loc[common].iloc[:, 0]
    all_dates = np.sort(common.get_level_values("date").unique())
    logger.info(
        "Window dataset: %d stocks, %d dates, lookback=%d, dilation=%d, features=%d",
        len(x_windows),
        len(all_dates),
        lookback,
        dilation,
        len(feature_cols),
    )
    return WindowDataset(
        x_windows=x_windows,
        y=y_series,
        w=w_series,
        all_dates=all_dates,
        feature_cols=feature_cols,
        window_dates=window_dates,
        available_on=available_on.reindex(common),
    )


def filter_by_range(dates: np.ndarray, start: int, end: int) -> np.ndarray:
    """Return boolean mask for dates in [start, end]."""
    return (dates >= start) & (dates <= end)
