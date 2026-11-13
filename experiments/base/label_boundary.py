"""Fixed label-availability rules shared by Search and experiment trainers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


POLICY_VERSION = 1


def label_horizon(dataset: dict) -> int:
    value = dataset.get("label_horizon")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("dataset.label_horizon must be a positive number of trading bars")
    return value


def validate_label_protocol(dataset: dict) -> None:
    """Reject a Search information cutoff that reaches any OOD test window."""
    label_horizon(dataset)
    search = dataset.get("search_range")
    if search is None:
        return
    if len(search) != 2 or int(search[0]) > int(search[1]):
        raise ValueError("search_range must contain an ordered start and end")
    starts = []
    evaluation = dataset.get("evaluate_range")
    if evaluation:
        starts.append(int(evaluation[0]))
    splits = dataset.get("splits", [])
    if isinstance(splits, dict):
        splits = splits.get("evaluate", [])
    starts.extend(int(split["test_range"][0]) for split in splits if split.get("test_range"))
    if starts and int(search[1]) >= min(starts):
        raise ValueError("Search end must precede every OOD test start")


def date_numbers(values, *, allow_missing=False) -> np.ndarray:
    """Normalize daily dates without interpreting YYYYMMDD integers as nanoseconds."""
    values = pd.Series(values)
    if pd.api.types.is_numeric_dtype(values.dtype):
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        present = numbers[~np.isnan(numbers)]
        if (not np.isfinite(present).all() or (present != np.trunc(present)).any()
                or (not allow_missing and np.isnan(numbers).any())):
            raise ValueError("Dates must be valid daily timestamps or YYYYMMDD values")
        # Validate unique days, not millions of repeated panel timestamps.
        pd.to_datetime(np.unique(present).astype(np.int64).astype(str),
                       format="%Y%m%d", errors="raise")
        return numbers
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        parsed = pd.to_datetime(values)
    else:
        text = values.astype("string").str.replace(r"\.0$", "", regex=True)
        compact = text.str.fullmatch(r"\d{8}").fillna(False)
        parsed = pd.to_datetime(text.where(compact), format="%Y%m%d", errors="coerce")
        other = pd.to_datetime(text.where(~compact), errors="coerce")
        parsed = parsed.fillna(other)
    invalid = parsed.isna() & values.notna()
    if invalid.any() or (not allow_missing and parsed.isna().any()):
        raise ValueError("Dates must be valid daily timestamps or YYYYMMDD values")
    return pd.to_numeric(parsed.dt.strftime("%Y%m%d"), errors="coerce").to_numpy(dtype=float)


def load_label_calendar(dataset: dict, fallback=None) -> np.ndarray:
    path = dataset.get("label_calendar_path") or dataset.get("index_path")
    if path:
        path = Path(path)
        frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
        column = next((name for name in ("date", "datetime") if name in frame), None)
        if column:
            values = frame[column]
        elif frame.index.name == "date":
            values = frame.index
        else:
            raise ValueError("The label calendar needs a date/datetime column or a date index")
    elif fallback is not None:
        values = fallback
    else:
        raise ValueError("Provide dataset.label_calendar_path or index_path for label maturity")
    return np.unique(date_numbers(values).astype(np.int64))


def load_label_availability(dataset: dict, index: pd.MultiIndex, *, calendar=None) -> pd.Series:
    """Resolve maturity on the full calendar, never on per-stock or clipped histories."""
    horizon = label_horizon(dataset)
    validate_label_protocol(dataset)
    if not isinstance(index, pd.MultiIndex) or not index.is_unique:
        raise ValueError("Label rows must have a unique (date, stock_code) index")
    calendar = load_label_calendar(dataset, calendar)
    origins = date_numbers(index.get_level_values("date")).astype(np.int64)
    positions = pd.Index(calendar).get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("The label calendar does not cover every label origin")
    ends = positions + horizon
    expected = np.full(len(index), np.nan)
    covered = ends < len(calendar)
    expected[covered] = calendar[ends[covered]]
    path = dataset.get("label_available_on_path")
    if not path:
        return pd.Series(expected, index=index, name="available_on")

    frame = pd.read_parquet(path)
    if "available_on" not in frame:
        raise ValueError("label_available_on_path must contain an available_on column")
    if isinstance(frame.index, pd.MultiIndex):
        if list(frame.index.names) != ["date", "stock_code"]:
            raise ValueError("Per-row availability must use a (date, stock_code) index")
        frame = frame.copy()
        frame.index = pd.MultiIndex.from_arrays(
            [date_numbers(frame.index.get_level_values("date")).astype(np.int64),
             frame.index.get_level_values("stock_code")], names=["date", "stock_code"])
        keys = pd.MultiIndex.from_arrays([origins, index.get_level_values("stock_code")],
                                         names=["date", "stock_code"])
    else:
        dates = frame["date"] if "date" in frame else frame.index
        frame = frame.copy()
        frame.index = pd.Index(date_numbers(dates).astype(np.int64), name="date")
        keys = pd.Index(origins, name="date")
    if not frame.index.is_unique or not keys.isin(frame.index).all():
        raise ValueError("Label availability must cover every origin without duplicate keys")
    actual = date_numbers(frame["available_on"].reindex(keys), allow_missing=True)
    present = np.isfinite(actual)
    if not np.isin(actual[present], calendar).all():
        raise ValueError("The full label calendar must cover every explicit maturity date")
    if (present & (~covered | (actual <= origins) | (actual < expected))).any():
        raise ValueError("Label availability cannot precede the declared forward-return horizon")
    return pd.Series(actual, index=index, name="available_on")


def mask_labels_at_cutoff(y, w, available_on, cutoff):
    """Hide immature targets while preserving feature rows and official date ranges."""
    if not y.index.equals(w.index) or not y.index.equals(available_on.index):
        raise ValueError("Labels, weights and availability must have identical indices")
    ready = available_on.notna() & available_on.le(int(cutoff))
    return y.where(ready, np.nan, axis=0), w.where(ready, 0.0, axis=0)


@dataclass
class SplitLabels:
    row_mask: np.ndarray
    eligible_mask: np.ndarray
    y: pd.Series
    w: pd.Series
    audit: dict


def split_label_views(y, w, available_on, split: dict, dataset: dict) -> dict[str, SplitLabels]:
    """Purge train/valid at their own ends, including rolling OOD internal splits.

    Test labels are offline scoring truth and are not purged at test.end.
    They never enter either fitting or early stopping.
    """
    label_horizon(dataset)
    if not y.index.equals(w.index) or not y.index.equals(available_on.index):
        raise ValueError("Labels, weights and availability must have identical indices")
    train, valid, test = (split.get(key) for key in ("train_range", "valid_range", "test_range"))
    if not train or not valid or int(train[1]) >= int(valid[0]):
        raise ValueError("Split requires train.end < valid.start")
    if test and int(valid[1]) >= int(test[0]):
        raise ValueError("Split requires valid.end < test.start")
    search_end = (dataset.get("search_range") or [None, None])[1]
    dates = date_numbers(y.index.get_level_values("date"))
    finite = np.isfinite(y.to_numpy(dtype=float)) & np.isfinite(w.to_numpy(dtype=float)) & w.gt(0)
    views = {}
    for name, window in (("train", train), ("valid", valid), ("test", test)):
        if window is None:
            continue
        start, end = map(int, window)
        if start > end:
            raise ValueError("Split date ranges must be ordered")
        rows = (dates >= start) & (dates <= end)
        cutoff = end if name != "test" else None
        if cutoff is not None and not test and search_end is not None:
            cutoff = min(cutoff, int(search_end))
        ready = available_on.notna()
        if cutoff is not None:
            ready &= available_on.le(cutoff)
        eligible = (rows & finite & ready).to_numpy(dtype=bool)
        if name != "test" and not eligible.any():
            raise ValueError(f"No eligible {name} labels remain after maturity filtering at {cutoff}")
        visible = finite & ready
        views[name] = SplitLabels(
            row_mask=rows, eligible_mask=eligible,
            y=y.loc[rows].where(visible.loc[rows], np.nan),
            w=w.loc[rows].where(visible.loc[rows], 0.0),
            audit={"policy_version": POLICY_VERSION, "cutoff": cutoff,
                   "rows": int(rows.sum()), "eligible_rows": int(eligible.sum()),
                   "immature_rows": int((rows & ~ready).sum())})
    return views
