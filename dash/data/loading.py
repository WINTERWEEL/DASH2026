import os
import sys
import pandas as pd
import glob
import json
import logging
import re
import time
from typing import Any, List, Optional, Union, Tuple, Dict
from pathlib import Path
import numpy as np

from experiments.base.label_boundary import label_horizon, load_label_availability, mask_labels_at_cutoff

from dash.metrics.metric_schema import round_metric_schema, round_metric_value
from dash.data.panel import read_prediction_csv


logger = logging.getLogger(__name__)

_FACTOR_INPUT_CACHE_VERSION = 2
_FACTOR_INPUT_CACHE_FILES = {
    "train_df": "train_features.parquet",
    "inference_df": "inference_features.parquet",
    "y": "search_label.parquet",
    "w": "search_weight.parquet",
}

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_QA1_ROOT = os.path.join(_PROJECT_ROOT, "examples", "QA1")
if _QA1_ROOT not in sys.path:
    sys.path.insert(0, _QA1_ROOT)


def _get_search_splits_cfg(protocol_config: Dict[str, Any]) -> Dict[str, Any]:
    dataset_cfg = protocol_config.get("dataset") or {}
    splits_cfg = dataset_cfg.get("splits") or {}
    search_cfg = splits_cfg.get("search") or {}
    return search_cfg if isinstance(search_cfg, dict) else {}


def get_split_date_dict(protocol_config: Dict[str, Any], split_scope: str = "all") -> Dict[str, Any]:
    search_cfg = _get_search_splits_cfg(protocol_config)
    variable_splits = search_cfg.get("variable") or []
    common_splits = search_cfg.get("common") or []

    if split_scope == "common":
        date_range = common_splits
        start_idx = len(variable_splits) + 1
    elif split_scope == "all":
        if "variable" in search_cfg:
            date_range = variable_splits + common_splits
        else:
            date_range = search_cfg if isinstance(search_cfg, list) else common_splits
        start_idx = 1
    else:
        raise ValueError(f"Unsupported split_scope: {split_scope}")

    split_date_dict = {}
    for offset, split in enumerate(date_range):
        split_date_dict[f"split_{start_idx + offset}"] = split
    return split_date_dict


def get_search_common_split_names(protocol_config: Dict[str, Any]) -> List[str]:
    return list(get_split_date_dict(protocol_config, split_scope="common").keys())

def load_prediction_splits(input_path: str,split_dict: Dict[str, Any]) -> pd.DataFrame:
    fit_dir = os.path.join(input_path)
    frames = {}
    for split_dir_name in split_dict.keys():
        split_dir = os.path.join(fit_dir, split_dir_name)
        if not os.path.isdir(split_dir):
            continue

        split_parts = []
        for subset_name in ("train", "valid"):
            subset_dir = os.path.join(split_dir, subset_name)
            if not os.path.isdir(subset_dir):
                continue
            yhat_df, y_df, w_df = read_data(subset_dir)
            if yhat_df.empty:
                continue
            split_parts.append(yhat_df.join(y_df, how="outer").join(w_df, how="outer"))

        if not split_parts:
            continue

        long_df = pd.concat(split_parts, axis=0).sort_index()
        long_df.index = long_df.index.set_names(["date", "stock_code"])
        frames[split_dir_name] = long_df
    if not frames:
        raise ValueError(f"No prediction data found under {fit_dir}")
    return frames


def load_olhcv_df(olhcv_path: str) -> pd.DataFrame:
    df = pd.read_parquet(olhcv_path)
    if isinstance(df.index, pd.MultiIndex) and df.index.nlevels >= 2:
        df = df.copy()
        df.index = df.index.set_names(["date", "stock_code"])
        d_idx = pd.to_datetime(df.index.get_level_values("date"))
        s_idx = df.index.get_level_values("stock_code")
        df.index = pd.MultiIndex.from_arrays(
            [d_idx.strftime("%Y%m%d").astype(int), s_idx],
            names=["date", "stock_code"],
        )
        d_level = df.index.get_level_values("date")
        df = df[(d_level >= 20050101) & (d_level <= 20221231)]
        return df.sort_index()

    long_df = _ensure_long_df(df, prefix=None)
    long_df["date"] = pd.to_datetime(long_df["date"]).dt.strftime("%Y%m%d").astype(int)
    long_df = long_df[(long_df["date"] >= 20050101) & (long_df["date"] <= 20221231)]

    return long_df.set_index(["date", "stock_code"], drop=True).sort_index()

def load_index_df(index_path) -> pd.DataFrame:
    index_df = pd.read_csv(index_path)
    index_df["datetime"] = pd.to_datetime(index_df["datetime"])
    index_df["datetime"] = index_df["datetime"].dt.normalize()
    index_df = index_df.rename(columns={"datetime": "date", "close": "market_close", "open": "market_open", "high": "market_high", "low": "market_low", "volume": "market_volume"})

    index_df = index_df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    index_df = (
        index_df.drop(columns=["symbol"], errors="ignore")
        .set_index("date")
        .sort_index()
    )
    return index_df

def _parse_yyyymmdd_from_filename(path: str) -> Optional[int]:

    base = os.path.basename(path)
    m = re.search(r"(\d{8})", base)
    return int(m.group(1)) if m else None


def read_data(
    input_dir: str,
    start_date: Optional[Union[int, str]] = None,
    end_date: Optional[Union[int, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:


    if start_date is not None and end_date is None:
        raise ValueError("end_date must be provided when start_date is not None")
    if end_date is not None and start_date is None:
        raise ValueError("start_date must be provided when end_date is not None")

    start = int(start_date) if start_date is not None else None
    end = int(end_date) if end_date is not None else None

    all_files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    yhat_files = all_files
    if start is not None:
        yhat_files = [
            f
            for f in all_files
            if (d := _parse_yyyymmdd_from_filename(f)) is not None and start <= d <= end
        ]
        if not yhat_files:
            avail = sorted(
                d for f in all_files if (d := _parse_yyyymmdd_from_filename(f)) is not None
            )
            if avail:
                raise FileNotFoundError(
                    f"No yhat CSVs found in requested range [{start}, {end}] under {input_dir}. "
                    f"Available filename dates look like [{avail[0]}, {avail[-1]}]."
                )
            raise FileNotFoundError(
                f"No yhat CSVs found in requested range [{start}, {end}] under {input_dir}."
            )

    frames = []
    for fp in yhat_files:
        df = read_prediction_csv(fp)


        if len(df.columns) > 0 and (df.columns[0] == "" or str(df.columns[0]).startswith("Unnamed")):
            df = df.drop(columns=[df.columns[0]])


        if "weight" in df.columns and "w" not in df.columns:
            df = df.rename(columns={"weight": "w"})


        if "date" not in df.columns:
            d = _parse_yyyymmdd_from_filename(fp)
            if d is None:
                raise ValueError(f"Cannot infer date for file without 'date' column: {fp}")
            df["date"] = d

        required = {"stock_code", "date", "yhat", "y", "w"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {fp}; got {list(df.columns)}")

        df = df.loc[:, ["date", "stock_code", "yhat", "y", "w"]].copy()
        df["date"] = df["date"].astype(int)


        if start is not None:
            df = df[(df["date"] >= start) & (df["date"] <= end)]

        if len(df) > 0:
            frames.append(df)

    if not frames:
        empty = pd.DataFrame()
        return empty, empty, empty

    all_df = pd.concat(frames, ignore_index=True)


    all_df = all_df.drop_duplicates(subset=["date", "stock_code"], keep="last")

    all_df = all_df.set_index(["date", "stock_code"]).sort_index()
    yhat_df = all_df[["yhat"]].copy()
    y_df = all_df[["y"]].copy()
    w_df = all_df[["w"]].copy()

    return yhat_df, y_df, w_df


def _ensure_long_df(
    df: pd.DataFrame, value_name: Optional[str] = None, prefix: Optional[str] = None
) -> pd.DataFrame:
    if {"date", "stock_code"}.issubset(df.columns):
        out = df.copy()
        if value_name and value_name in out.columns:
            return out
        if value_name and out.shape[1] == 3:
            out = out.rename(columns={out.columns[-1]: value_name})
        return out
    if isinstance(df.index, pd.MultiIndex) and df.index.nlevels >= 2:
        out = df.reset_index()
        out = out.rename(columns={out.columns[0]: "date", out.columns[1]: "stock_code"})
        if prefix:
            out = out.rename(
                columns={
                    c: f"{prefix}_{c}" for c in out.columns if c not in {"date", "stock_code"}
                }
            )
        return out
    if {"date", "stock_code"}.issubset(df.columns):
        out = df.copy()
        return out
    if {"date", "ticker"}.issubset(df.columns):
        out = df.rename(columns={"ticker": "stock_code"}).copy()
        return out
    if {"date", "symbol"}.issubset(df.columns):
        out = df.rename(columns={"symbol": "stock_code"}).copy()
        return out
    if df.index.nlevels == 1 and not isinstance(df.columns, pd.MultiIndex):
        stacked = df.stack(dropna=False)
        out = stacked.reset_index()
        out = out.rename(
            columns={
                out.columns[0]: "date",
                out.columns[1]: "stock_code",
                out.columns[2]: value_name or "value",
            }
        )
        return out
    raise ValueError("Unable to normalize DataFrame to long format with date/stock_code.")


def attach_index_features(
    prediction_splits: Dict[str, pd.DataFrame],
    index_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:


    index_aligned = index_df.copy().reset_index()
    index_aligned.columns = ["date", *index_aligned.columns[1:]]
    index_aligned["date"] = pd.to_datetime(index_aligned["date"]).dt.strftime("%Y%m%d").astype(int)
    index_aligned = index_aligned.drop_duplicates(subset=["date"], keep="last")

    merged_prediction_splits: Dict[str, pd.DataFrame] = {}
    for split_name, df in prediction_splits.items():
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError(f"{split_name} must use a MultiIndex.")

        level_names = list(df.index.names)
        if len(level_names) < 2:
            raise ValueError(f"{split_name} must have at least two index levels.")

        date_level_name = level_names[0] if level_names[0] is not None else "date"
        stock_level_name = level_names[1] if level_names[1] is not None else "stock_code"

        split_reset = df.reset_index().copy()
        split_reset = split_reset.rename(
            columns={date_level_name: "date", stock_level_name: "stock_code"}
        )
        split_reset["date"] = pd.to_numeric(split_reset["date"], errors="coerce").astype("Int64")

        merged_df = split_reset.merge(index_aligned, on="date", how="left")
        merged_df = merged_df.set_index(["date", "stock_code"]).sort_index()
        merged_df.index = merged_df.index.set_names(["date", "stock_code"])
        merged_prediction_splits[split_name] = merged_df

    return merged_prediction_splits


def _factor_input_source_signature(
    x_path: str,
    y_path: str,
    w_path: str,
    search_range: List[int],
    evaluate_range: List[int],
    index_path: str,
    dataset_config: Dict[str, Any],
) -> Dict[str, Any]:
    def _file_signature(path: str) -> Dict[str, Any]:
        resolved = os.path.abspath(path)
        stat = os.stat(resolved)
        return {
            "path": resolved,
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }

    return {
        "cache_version": _FACTOR_INPUT_CACHE_VERSION,
        "sources": {
            "x": _file_signature(x_path),
            "y": _file_signature(y_path),
            "w": _file_signature(w_path),
            "index": _file_signature(index_path),
        },
        "search_range": [int(value) for value in search_range],
        "evaluate_range": [int(value) for value in evaluate_range],
        "label_boundary": {
            "label_horizon": label_horizon(dataset_config),
            **{key: _file_signature(dataset_config[key]) if dataset_config.get(key) else None
               for key in ("label_available_on_path", "label_calendar_path")},
        },
    }


def _read_factor_input_cache(
    cache_dir: str,
    expected_signature: Dict[str, Any],
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    metadata_path = os.path.join(cache_dir, "manifest.json")
    if not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("source_signature") != expected_signature:
            logger.info("FactorBase input cache invalidated by changed source/config signature.")
            return None
        frames = {
            key: pd.read_parquet(os.path.join(cache_dir, filename))
            for key, filename in _FACTOR_INPUT_CACHE_FILES.items()
        }
        return frames["train_df"], frames["inference_df"], frames["y"], frames["w"]
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        logger.warning("Unable to restore FactorBase input cache; rebuilding it.", exc_info=True)
        return None


def _write_factor_input_cache(
    cache_dir: str,
    source_signature: Dict[str, Any],
    train_df: pd.DataFrame,
    inference_df: pd.DataFrame,
    y: Union[pd.Series, pd.DataFrame],
    w: Union[pd.Series, pd.DataFrame],
) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    frames = {
        "train_df": train_df,
        "inference_df": inference_df,
        "y": y.to_frame() if isinstance(y, pd.Series) else y,
        "w": w.to_frame() if isinstance(w, pd.Series) else w,
    }
    for key, frame in frames.items():
        destination = os.path.join(cache_dir, _FACTOR_INPUT_CACHE_FILES[key])
        temporary = f"{destination}.tmp"
        frame.to_parquet(temporary)
        os.replace(temporary, destination)

    metadata_path = os.path.join(cache_dir, "manifest.json")
    temporary_metadata_path = f"{metadata_path}.tmp"
    metadata = {
        "source_signature": source_signature,
        "frames": {
            key: {
                "file": filename,
                "rows": int(len(frames[key])),
                "columns": [str(column) for column in frames[key].columns],
            }
            for key, filename in _FACTOR_INPUT_CACHE_FILES.items()
        },
    }
    with open(temporary_metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=True, indent=2)
    os.replace(temporary_metadata_path, metadata_path)


def read_init_data(
    x_path: str,
    y_path: str,
    w_path: str,
    search_range: List[int],
    evaluate_range: List[int],
    index_path: str,
    *,
    dataset_config: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str] = None,
    read_cache: bool = False,
    write_cache: bool = False,
):
    label_config = {**(dataset_config or {}), "index_path": index_path,
                    "search_range": list(search_range), "evaluate_range": list(evaluate_range)}
    label_horizon(label_config)
    source_signature = None
    started_at = time.monotonic()
    if cache_dir and (read_cache or write_cache):
        source_signature = _factor_input_source_signature(
            x_path,
            y_path,
            w_path,
            search_range,
            evaluate_range,
            index_path,
            label_config,
        )
    if cache_dir and read_cache and source_signature is not None:
        cached = _read_factor_input_cache(cache_dir, source_signature)
        if cached is not None:
            logger.info(
                "FactorBase input cache hit (%s, %.2fs).",
                cache_dir,
                time.monotonic() - started_at,
            )
            return cached

    df = pd.read_parquet(x_path)
    df = df.sort_index()


    if isinstance(df.index, pd.MultiIndex):
        date_idx = df.index.get_level_values('date')
        stock_idx = df.index.get_level_values('stock_code')
        if pd.api.types.is_datetime64_any_dtype(date_idx):
            date_int = pd.to_datetime(date_idx).strftime('%Y%m%d').astype(int)
            df.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])
        elif not pd.api.types.is_integer_dtype(date_idx):
            date_int = pd.to_numeric(date_idx, errors='coerce').astype(int)
            df.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])

    dates = df.index.get_level_values('date').values
    mask = (dates >= search_range[0]) & (dates <= search_range[1])
    train_df = df[mask].sort_index()
    mask = (dates >= evaluate_range[0]) & (dates <= evaluate_range[1])
    inference_df = df[mask].sort_index()

    y = pd.read_parquet(y_path)
    y = y.sort_index()


    if isinstance(y.index, pd.MultiIndex):
        date_idx = y.index.get_level_values('date')
        stock_idx = y.index.get_level_values('stock_code')
        if pd.api.types.is_datetime64_any_dtype(date_idx):
            date_int = pd.to_datetime(date_idx).strftime('%Y%m%d').astype(int)
            y.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])
        elif not pd.api.types.is_integer_dtype(date_idx):
            date_int = pd.to_numeric(date_idx, errors='coerce').astype(int)
            y.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])

    available_on = load_label_availability(label_config, y.index)
    dates = y.index.get_level_values('date').values
    mask = (dates >= search_range[0]) & (dates <= search_range[1])
    y = y[mask]
    y = y.sort_index()

    w = pd.read_parquet(w_path)
    w = w.sort_index()


    if isinstance(w.index, pd.MultiIndex):
        date_idx = w.index.get_level_values('date')
        stock_idx = w.index.get_level_values('stock_code')
        if pd.api.types.is_datetime64_any_dtype(date_idx):
            date_int = pd.to_datetime(date_idx).strftime('%Y%m%d').astype(int)
            w.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])
        elif not pd.api.types.is_integer_dtype(date_idx):
            date_int = pd.to_numeric(date_idx, errors='coerce').astype(int)
            w.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])

    dates = w.index.get_level_values('date').values
    mask = (dates >= search_range[0]) & (dates <= search_range[1])
    w = w[mask]
    w = w.sort_index()
    y, w = mask_labels_at_cutoff(y, w, available_on.reindex(y.index), search_range[1])

    index_df = pd.read_csv(index_path)
    index_df["datetime"] = pd.to_datetime(index_df["datetime"])
    index_df = index_df.rename(columns={"datetime": "date", "close": "market_close", "open": "market_open", "high": "market_high", "low": "market_low", "volume": "market_volume"})


    index_df["date"] = pd.to_datetime(index_df["date"]).dt.strftime('%Y%m%d').astype(int)

    index_df = index_df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    index_df = (
        index_df.drop(columns=["symbol"], errors="ignore")
        .set_index("date")
        .sort_index()
    )


    index_df = index_df.reindex(df.index.get_level_values("date").unique()).copy()


    index_df_expanded = pd.DataFrame(
        index=df.index,
        columns=index_df.columns
    )
    for col in index_df.columns:
        index_df_expanded[col] = index_df[col].reindex(df.index.get_level_values("date")).values
    index_df = index_df_expanded

    dates = index_df.index.get_level_values('date').values
    mask = (dates >= search_range[0]) & (dates <= search_range[1])
    train_index_df = index_df[mask].sort_index()
    mask = (dates >= evaluate_range[0]) & (dates <= evaluate_range[1])
    inference_index_df = index_df[mask].sort_index()
    train_df = pd.concat([train_df, train_index_df], axis=1)
    inference_df = pd.concat([inference_df, inference_index_df], axis=1)

    if cache_dir and write_cache and source_signature is not None:
        cache_started_at = time.monotonic()
        _write_factor_input_cache(
            cache_dir,
            source_signature,
            train_df,
            inference_df,
            y,
            w,
        )
        logger.info(
            "FactorBase input cache written (%s, %.2fs).",
            cache_dir,
            time.monotonic() - cache_started_at,
        )

    logger.info("FactorBase input data ready in %.2fs.", time.monotonic() - started_at)

    return train_df, inference_df, y, w


def load_csv_from_yhat(yhat_dir: str, splits=(4, 5, 6)) -> pd.DataFrame:


    def _read_csv(path: str) -> pd.DataFrame:
        df = read_prediction_csv(path)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        return df

    def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
        rename = {}
        if "ticker" in df.columns and "stock_code" not in df.columns:
            rename["ticker"] = "stock_code"
        if "pred" in df.columns and "yhat" not in df.columns:
            rename["pred"] = "yhat"
        if "label" in df.columns and "y" not in df.columns:
            rename["label"] = "y"
        if "w" in df.columns and "weight" not in df.columns:
            rename["w"] = "weight"
        if rename:
            df = df.rename(columns=rename)

        required = ["date", "stock_code", "yhat", "y"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns {missing} in yhat CSV.")

        if "weight" not in df.columns:
            df["weight"] = 1.0

        df = df[["date", "stock_code", "yhat", "y", "weight"]].copy()

        if not np.issubdtype(df["date"].dtype, np.integer):
            try:
                dts = pd.to_datetime(df["date"])
                df["date"] = dts.dt.strftime("%Y%m%d").astype(np.int32)
            except Exception:
                pass

        df["yhat"] = pd.to_numeric(df["yhat"], errors="coerce").astype(np.float32)
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
        return df

    frames: list[pd.DataFrame] = []
    for split_id in splits:
        split_base = os.path.join(yhat_dir, f"split_{split_id}")
        split_dir = None
        for sub in ("yhat", "test"):
            cand = os.path.join(split_base, sub)
            if os.path.isdir(cand):
                split_dir = cand
                break
        if split_dir is None:
            continue
        for fname in sorted(os.listdir(split_dir)):
            if not fname.endswith(".csv"):
                continue
            fpath = os.path.join(split_dir, fname)
            frames.append(_normalize_cols(_read_csv(fpath)))

    if not frames:
        return pd.DataFrame(columns=["date", "stock_code", "yhat", "y", "weight"])

    return pd.concat(frames, ignore_index=True)


def mean_daily_ic_from_yhat(base_fit_dir: str, splits=(4, 5, 6)) -> dict:


    df = load_csv_from_yhat(base_fit_dir, splits=splits)
    if df.empty:
        return {"ic": None, "rank_ic": None, "icir": None, "rank_icir": None}

    eps = 1e-9
    min_obs_per_day = 30
    daily_ic: List[float] = []
    daily_rank_ic: List[float] = []

    for _, g in df.groupby("date"):
        g = g[g["weight"] == 1][["y", "yhat"]].dropna()
        if len(g) < min_obs_per_day:
            continue
        y_val = g["y"].astype(float)
        p_val = g["yhat"].astype(float)
        if y_val.std(ddof=0) < eps or p_val.std(ddof=0) < eps:
            continue
        ic_val = float(p_val.corr(y_val, method="pearson"))
        rk_val = float(p_val.corr(y_val, method="spearman"))
        if np.isfinite(ic_val):
            daily_ic.append(ic_val)
        if np.isfinite(rk_val):
            daily_rank_ic.append(rk_val)

    def _mean(arr: List[float]) -> Optional[float]:
        return float(np.nanmean(arr)) if arr else None

    def _ir(arr: List[float]) -> Optional[float]:
        if not arr:
            return None
        sd = float(np.std(arr, ddof=0))
        if abs(sd) < eps:
            return None
        return float(np.nanmean(arr) / sd)

    mic = _mean(daily_ic)
    mrk = _mean(daily_rank_ic)
    icir_value = _ir(daily_ic)
    rank_icir_value = _ir(daily_rank_ic)
    return {
        "ic": round_metric_value(mic) if mic is not None else None,
        "rank_ic": round_metric_value(mrk) if mrk is not None else None,
        "icir": round_metric_value(icir_value) if icir_value is not None else None,
        "rank_icir": round_metric_value(rank_icir_value) if rank_icir_value is not None else None,
    }


def compute_inference_score_from_test_predictions(
    fit_root: str,
    test_start_date: int = 20230101,
    test_end_date: int = 20251031,
    min_obs_per_day: int = 30,
    eps: float = 1e-9,
) -> Optional[Dict[str, Any]]:


    if not os.path.isdir(fit_root):
        return None
    prediction_root = Path(fit_root)
    test_frames: List[pd.DataFrame] = []
    for split_dir in sorted(prediction_root.glob("split_*")):
        test_dir = split_dir / "test"
        if not test_dir.is_dir():
            continue
        for csv_path in sorted(test_dir.glob("*.csv")):
            df = read_prediction_csv(csv_path)
            if "Unnamed: 0" in df.columns:
                df = df.drop(columns=["Unnamed: 0"])
            rename_map = {}
            if "pred" in df.columns and "yhat" not in df.columns:
                rename_map["pred"] = "yhat"
            if "label" in df.columns and "y" not in df.columns:
                rename_map["label"] = "y"
            if "w" in df.columns and "weight" not in df.columns:
                rename_map["w"] = "weight"
            if rename_map:
                df = df.rename(columns=rename_map)
            required_columns = {"date", "stock_code", "yhat", "y"}
            if not required_columns.issubset(df.columns):
                continue
            if "weight" not in df.columns:
                df["weight"] = 1.0
            df = df[["date", "stock_code", "yhat", "y", "weight"]].copy()
            df["date"] = pd.to_numeric(df["date"], errors="coerce")
            df["yhat"] = pd.to_numeric(df["yhat"], errors="coerce")
            df["y"] = pd.to_numeric(df["y"], errors="coerce")
            df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
            df = df.dropna(subset=["date", "yhat", "y"])
            if df.empty:
                continue
            df["date"] = df["date"].astype(int)
            df = df[(df["date"] >= int(test_start_date)) & (df["date"] <= int(test_end_date))]
            if not df.empty:
                test_frames.append(df)

    if not test_frames:
        return None

    all_test_df = pd.concat(test_frames, ignore_index=True)
    daily_ic: List[float] = []
    daily_rank_ic: List[float] = []

    for _, group in all_test_df.groupby("date"):
        group = group[group["weight"] == 1][["y", "yhat"]].dropna()
        if len(group) < min_obs_per_day:
            continue
        y_val = group["y"].astype(float)
        pred_val = group["yhat"].astype(float)
        if y_val.std(ddof=0) < eps or pred_val.std(ddof=0) < eps:
            continue
        ic_val = float(pred_val.corr(y_val, method="pearson"))
        rank_ic_val = float(pred_val.corr(y_val, method="spearman"))
        if np.isfinite(ic_val):
            daily_ic.append(ic_val)
        if np.isfinite(rank_ic_val):
            daily_rank_ic.append(rank_ic_val)

    def _mean(values: List[float]) -> Optional[float]:
        return float(np.nanmean(values)) if values else None

    def _ir(values: List[float]) -> Optional[float]:
        if not values:
            return None
        std_val = float(np.std(values, ddof=0))
        if abs(std_val) < eps:
            return None
        return float(np.nanmean(values) / std_val)

    return round_metric_schema({
        "test_start_date": int(test_start_date),
        "test_end_date": int(test_end_date),
        "ic_mean": _mean(daily_ic),
        "rank_ic_mean": _mean(daily_rank_ic),
        "icir": _ir(daily_ic),
        "rank_icir": _ir(daily_rank_ic),
        "n_test_rows": int(len(all_test_df)),
        "n_test_days": int(all_test_df["date"].nunique()),
    })


def evaluate_inference(outdir: str, rolling_evaluation: list, split_start: int = 4) -> dict:


    eps = 1e-9
    min_obs_per_day = 30

    frames = []
    for i, sc in enumerate(rolling_evaluation):
        test_range = sc.get("test_range")
        if test_range is None:
            continue
        split_id = split_start + i
        split_df = load_csv_from_yhat(outdir, splits=(split_id,))
        if split_df.empty:
            continue
        t_start, t_end = int(test_range[0]), int(test_range[1])
        split_df = split_df[(split_df["date"] >= t_start) & (split_df["date"] <= t_end)]
        if not split_df.empty:
            frames.append(split_df)

    if not frames:
        return {"ic_mean": None, "rank_ic_mean": None, "icir": None, "rank_icir": None}

    df = pd.concat(frames, ignore_index=True)
    if "yhat" not in df.columns or "y" not in df.columns:
        return {"ic_mean": None, "rank_ic_mean": None, "icir": None, "rank_icir": None}

    df = df.set_index("date")

    daily_ic = []
    daily_rankic = []

    for date, g in df.groupby(level=0):
        if "weight" in g.columns:
            g = g[g["weight"] == 1]
        g = g[["y", "yhat"]].dropna()
        if len(g) < min_obs_per_day:
            continue
        y = g["y"].astype(float)
        p = g["yhat"].astype(float)
        if y.std(ddof=0) < eps or p.std(ddof=0) < eps:
            continue
        try:
            ic_val = float(p.corr(y, method="pearson"))
            rankic_val = float(p.corr(y, method="spearman"))
        except Exception:
            continue
        if np.isfinite(ic_val):
            daily_ic.append(ic_val)
        if np.isfinite(rankic_val):
            daily_rankic.append(rankic_val)

    def _mean(arr):
        return float(np.nanmean(arr)) if arr else None

    def _std(arr):
        return float(np.std(arr, ddof=0)) if arr else None

    def _ir(arr):
        mu, sd = _mean(arr), _std(arr)
        if mu is None or sd is None or abs(sd) < eps:
            return None
        return float(mu / sd)

    return {
        "ic_mean": _mean(daily_ic),
        "rank_ic_mean": _mean(daily_rankic),
        "icir": _ir(daily_ic),
        "rank_icir": _ir(daily_rankic),
    }


def _ymd_int_to_ts(ymd: int) -> pd.Timestamp:
    return pd.Timestamp(str(int(ymd)))


def _ts_to_ymd_int(ts: pd.Timestamp) -> int:
    return int(ts.normalize().strftime("%Y%m%d"))


def sample_train_split(
    sample_start_date: int,
    sample_end_date: int,
    start_date: int,
    end_date: int,
    train_year: int,
    valid_year: int,
    n: int,
    random_state: Optional[int] = None,
    min_valid_start_separation_days: int = 0,
) -> List[Dict[str, Tuple[int, int]]]:


    if n <= 0:
        return []
    if (
        not isinstance(min_valid_start_separation_days, int)
        or isinstance(min_valid_start_separation_days, bool)
        or min_valid_start_separation_days < 0
    ):
        raise ValueError(
            "min_valid_start_separation_days must be a non-negative integer, "
            f"got {min_valid_start_separation_days!r}"
        )

    rng = np.random.default_rng(random_state)
    t0 = _ymd_int_to_ts(sample_start_date).normalize()
    t1 = _ymd_int_to_ts(sample_end_date).normalize()

    s0 = _ymd_int_to_ts(start_date).normalize()
    s1 = _ymd_int_to_ts(end_date).normalize()

    if t0 > t1 or s0 > s1:
        raise ValueError(f"start_date {start_date} must be <= end_date {end_date}")

    all_valid_starts = pd.date_range(t0, t1, freq="D")
    if len(all_valid_starts) == 0:
        return []

    if min_valid_start_separation_days == 0:
        replace = n > len(all_valid_starts)
        idx = rng.choice(len(all_valid_starts), size=n, replace=replace)
    else:


        gap = min_valid_start_separation_days
        compressed_size = len(all_valid_starts) - (n - 1) * (gap - 1)
        if compressed_size < n:
            raise ValueError(
                "Cannot sample "
                f"{n} validation starts at least {gap} days apart from "
                f"[{sample_start_date}, {sample_end_date}]"
            )
        compressed_idx = np.sort(
            rng.choice(compressed_size, size=n, replace=False)
        )
        idx = compressed_idx + np.arange(n) * (gap - 1)

    out: List[Dict[str, Tuple[int, int]]] = []
    for i in idx:
        valid_start = all_valid_starts[i]
        valid_end = valid_start + pd.DateOffset(years=int(valid_year)) - pd.Timedelta(days=1)
        train_end = valid_start - pd.Timedelta(days=1)
        train_start = valid_start - pd.DateOffset(years=int(train_year))

        train_start_i = _ts_to_ymd_int(train_start)
        train_end_i = _ts_to_ymd_int(train_end)
        valid_start_i = _ts_to_ymd_int(valid_start)
        valid_end_i = _ts_to_ymd_int(valid_end)

        if train_start_i < int(start_date):
            train_start_i = int(start_date)
        if train_start_i > train_end_i:
            train_end_i = train_start_i

        out.append(
            {
                "train_range": (train_start_i, train_end_i),
                "valid_range": (valid_start_i, valid_end_i),
            }
        )
    return out
