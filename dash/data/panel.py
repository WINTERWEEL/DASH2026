from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_prediction_csv(path: str | Path) -> pd.DataFrame:
    """Keep identifiers opaque, including numeric codes with leading zeros."""
    return pd.read_csv(path, converters={"stock_code": str, "ticker": str})


def normalize_panel_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by integer dates and string stock identifiers."""
    if not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 2:
        raise ValueError("Panel data must have a two-level (date, stock_code) index.")
    dates = frame.index.get_level_values(0)
    stocks = frame.index.get_level_values(1)
    if dates.isna().any() or stocks.isna().any():
        raise ValueError("Panel index contains missing dates or stock identifiers.")
    if pd.api.types.is_integer_dtype(dates.dtype):
        dates = dates.astype(int)
    else:
        dates = pd.to_datetime(dates, errors="raise").strftime("%Y%m%d").astype(int)
    stocks = stocks.astype(str)
    if (stocks == "").any():
        raise ValueError("Panel index contains empty stock identifiers.")
    result = frame.copy()
    result.index = pd.MultiIndex.from_arrays([dates, stocks], names=["date", "stock_code"])
    if result.index.has_duplicates:
        raise ValueError("Panel index contains duplicate (date, stock_code) keys after normalization.")
    return result
