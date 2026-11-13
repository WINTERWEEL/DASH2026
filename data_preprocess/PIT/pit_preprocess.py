"""Build sparse point-in-time equity datasets for DASH.

The input is a CRSP-style raw bundle documented in
``data_preprocess/PIT/README.md``.
The output feature, target, weight, and universe tables share one sorted
``(date, stock_code)`` MultiIndex and contain only securities that are members
of the selected index on each date.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
COHORT_ALIASES = {
    "qqq": ("NASDAQ-100", "QQQ", "86755"),
    "nasdaq-100": ("NASDAQ-100", "QQQ", "86755"),
    "nasdaq100": ("NASDAQ-100", "QQQ", "86755"),
    "spy": ("S&P-500", "SPY", "84398"),
    "s&p-500": ("S&P-500", "SPY", "84398"),
    "sp500": ("S&P-500", "SPY", "84398"),
}

DSF_COLUMNS = [
    "permno",
    "date",
    "openprc",
    "askhi",
    "bidlo",
    "prc",
    "vol",
    "cfacpr",
    "cfacshr",
]
CIZ_COLUMNS = [
    "permno",
    "dlycaldt",
    "dlyopen",
    "dlyhigh",
    "dlylow",
    "dlyclose",
    "dlyvol",
    "dlyfacprc",
]
MEMBERSHIP_REQUIRED_COLUMNS = [
    "index_cohort",
    "permno",
    "start_date",
    "end_date",
    "mapping_status",
]
MEMBERSHIP_OPTIONAL_COLUMNS = [
    "membership_identifier",
    "source_ticker",
    "mapping_method",
    "confidence",
    "validity_kind",
]


@dataclass(frozen=True)
class PITPreprocessConfig:
    bundle_dir: str
    output_dir: str
    cohort: str
    warmup_start: str = "2004-01-01"
    start_date: str = "2005-01-01"
    end_date: str = "2025-10-31"
    label_tail_end: str = "2025-11-07"
    label_windows: tuple[int, ...] = (1, 3, 5, 10)
    target_window: int = 5
    beta_lookback_days: int = 252
    beta_min_observations: int = 20
    adjust_crsp_prices: bool = True
    overwrite: bool = False


def _cohort_metadata(value: str) -> tuple[str, str, str]:
    key = value.strip().lower()
    if key not in COHORT_ALIASES:
        allowed = ", ".join(sorted(COHORT_ALIASES))
        raise ValueError(f"Unknown cohort {value!r}; expected one of: {allowed}")
    return COHORT_ALIASES[key]


def _require_columns(
    frame: pd.DataFrame,
    required: Sequence[str],
    source: Path,
) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(
            f"{source} is missing required columns: {', '.join(missing)}"
        )


def _daily_grid(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Return the business-day grid used by the experiment data pipeline."""
    days = pd.bdate_range(start=pd.Timestamp(start), end=pd.Timestamp(end))
    return pd.DatetimeIndex(days + pd.Timedelta(hours=9, minutes=30), name="date")


def _safe_factor(values: pd.Series) -> pd.Series:
    factor = pd.Series(
        pd.to_numeric(values, errors="coerce").to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        ),
        index=values.index,
    )
    return factor.where(factor != 0.0)


def _numpy_float(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )


def _canonicalize_dsf(frame: pd.DataFrame, adjust: bool) -> pd.DataFrame:
    factor_price = _safe_factor(frame["cfacpr"]) if adjust else 1.0
    factor_volume = _safe_factor(frame["cfacshr"]) if adjust else 1.0
    return pd.DataFrame(
        {
            "date": pd.to_datetime(frame["date"], errors="raise")
            + pd.Timedelta(hours=9, minutes=30),
            "stock_code": frame["permno"].astype("Int64").astype(str),
            "open": np.abs(_numpy_float(frame["openprc"])) / factor_price,
            "high": np.abs(_numpy_float(frame["askhi"])) / factor_price,
            "low": np.abs(_numpy_float(frame["bidlo"])) / factor_price,
            "close": np.abs(_numpy_float(frame["prc"])) / factor_price,
            "volume": np.abs(_numpy_float(frame["vol"])) * factor_volume,
        }
    )


def _canonicalize_ciz(frame: pd.DataFrame, adjust: bool) -> pd.DataFrame:
    factor_price = _safe_factor(frame["dlyfacprc"]) if adjust else 1.0
    return pd.DataFrame(
        {
            "date": pd.to_datetime(frame["dlycaldt"], errors="raise")
            + pd.Timedelta(hours=9, minutes=30),
            "stock_code": frame["permno"].astype("Int64").astype(str),
            "open": np.abs(_numpy_float(frame["dlyopen"])) / factor_price,
            "high": np.abs(_numpy_float(frame["dlyhigh"])) / factor_price,
            "low": np.abs(_numpy_float(frame["dlylow"])) / factor_price,
            "close": np.abs(_numpy_float(frame["dlyclose"])) / factor_price,
            "volume": np.abs(_numpy_float(frame["dlyvol"])),
        }
    )


def _read_parquet_columns(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required raw-data file does not exist: {path}")
    try:
        return pd.read_parquet(path, columns=list(columns))
    except Exception as exc:
        raise ValueError(f"Unable to read required columns from {path}: {exc}") from exc


def _read_price_sources(bundle_dir: Path, prefix: str, adjust: bool) -> pd.DataFrame:
    dsf_path = bundle_dir / f"{prefix}_crsp_dsf.parquet"
    ciz_path = bundle_dir / f"{prefix}_crsp_ciz.parquet"
    tail_path = bundle_dir / f"{prefix}_crsp_ciz_label_tail.parquet"
    parts = [
        _canonicalize_dsf(_read_parquet_columns(dsf_path, DSF_COLUMNS), adjust),
        _canonicalize_ciz(_read_parquet_columns(ciz_path, CIZ_COLUMNS), adjust),
        _canonicalize_ciz(_read_parquet_columns(tail_path, CIZ_COLUMNS), adjust),
    ]
    panel = pd.concat(parts, ignore_index=True).dropna(
        subset=["date", "stock_code"]
    )
    duplicate = panel.duplicated(["date", "stock_code"], keep=False)
    if duplicate.any():
        examples = panel.loc[duplicate, ["date", "stock_code"]].head().to_dict(
            "records"
        )
        raise ValueError(f"Duplicate rows after DSF/CIZ merge: {examples}")
    return panel.set_index(["date", "stock_code"]).sort_index()


def read_membership(
    bundle_dir: Path,
    cohort: str,
    warmup_start: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    path = bundle_dir / "membership_id_links.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Required raw-data file does not exist: {path}")
    links = pd.read_csv(path)
    _require_columns(links, MEMBERSHIP_REQUIRED_COLUMNS, path)
    for column in MEMBERSHIP_OPTIONAL_COLUMNS:
        if column not in links:
            links[column] = pd.NA
    links = links.loc[
        links["index_cohort"].eq(cohort)
        & links["mapping_status"].eq("candidate_unique")
        & links["permno"].notna()
    ].copy()
    links["start_date"] = pd.to_datetime(links["start_date"], errors="raise")
    links["end_date"] = pd.to_datetime(links["end_date"], errors="raise")
    links = links.loc[
        links["end_date"].ge(warmup_start) & links["start_date"].le(end_date)
    ]
    links["start_date"] = links["start_date"].clip(lower=warmup_start)
    links["end_date"] = links["end_date"].clip(upper=end_date)
    links["stock_code"] = links["permno"].astype("Int64").astype(str)
    if links.empty:
        raise ValueError(f"No candidate_unique membership rows for {cohort}")
    return links.sort_values(["stock_code", "start_date", "end_date"])


def build_active_index(
    links: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.MultiIndex:
    """Expand membership intervals into a sparse daily universe."""
    pair_frames: list[pd.DataFrame] = []
    for row in links.itertuples(index=False):
        start = max(pd.Timestamp(row.start_date), start_date)
        end = min(pd.Timestamp(row.end_date), end_date)
        if start <= end:
            pair_frames.append(
                pd.DataFrame(
                    {
                        "date": _daily_grid(start, end),
                        "stock_code": str(row.stock_code),
                    }
                )
            )
    if not pair_frames:
        raise ValueError("Membership intervals do not overlap the output range")
    pairs = pd.concat(pair_frames, ignore_index=True).drop_duplicates()
    return pd.MultiIndex.from_frame(
        pairs.sort_values(["date", "stock_code"]),
        names=["date", "stock_code"],
    )


def build_return_frames(
    prices: pd.DataFrame,
    stock_codes: Sequence[str],
    timeline: pd.DatetimeIndex,
    label_windows: Sequence[int],
) -> dict[str, pd.DataFrame]:
    output: dict[str, pd.DataFrame] = {}
    for stock_code in stock_codes:
        try:
            close = prices.xs(stock_code, level="stock_code")["close"].reindex(
                timeline
            )
        except KeyError:
            close = pd.Series(np.nan, index=timeline, dtype=np.float64)
        returns = pd.DataFrame(index=timeline)
        for window in label_windows:
            returns[f"return{window}"] = close.shift(-window) / close - 1
        output[stock_code] = returns
    return output


def calculate_beta_adjusted_returns(
    stock_return_data: dict[str, pd.DataFrame],
    index_data: pd.DataFrame,
    label_windows: Sequence[int] = (1, 3, 5, 10),
    lookback_days: int = 252,
    min_observations: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the experiment's monthly-beta residualized forward targets."""
    index_return = pd.DataFrame(index=index_data.index)
    variable_names = [f"return{window}" for window in label_windows]
    for window in label_windows:
        index_return[f"return{window}"] = (
            index_data["close"].shift(-window) / index_data["close"] - 1
        )
    index_return = index_return.clip(-0.3, 0.3)
    n_dates = index_data.shape[0]
    adjusted = np.full(
        (len(stock_return_data), n_dates, len(variable_names)),
        np.nan,
    )
    months = index_data.index.to_period("M")

    for stock_idx, stock_symbol in enumerate(stock_return_data):
        stock_return = stock_return_data[stock_symbol]
        for variable_idx, variable_name in enumerate(variable_names):
            stock_values = stock_return[variable_name].to_numpy()
            index_values = index_return[variable_name].to_numpy()
            betas = np.full(n_dates, np.nan)
            current_beta = np.nan
            current_month = None
            for date_idx, year_month in enumerate(months):
                if year_month != current_month:
                    start_idx = max(0, date_idx - lookback_days)
                    y_window = stock_values[start_idx:date_idx]
                    x_window = index_values[start_idx:date_idx]
                    valid = ~(np.isnan(y_window) | np.isnan(x_window))
                    if int(valid.sum()) >= min_observations:
                        model = LinearRegression()
                        model.fit(x_window[valid].reshape(-1, 1), y_window[valid])
                        current_beta = float(model.coef_[0])
                    current_month = year_month
                betas[date_idx] = current_beta
            adjusted[stock_idx, :, variable_idx] = (
                stock_values - index_values * betas
            )

    weights = np.where(np.isnan(adjusted), 0, 1).astype(np.float32)
    adjusted = np.nan_to_num(adjusted, nan=0.0).clip(-0.3, 0.3)
    return adjusted, weights


def _matrix_to_long(
    matrix: np.ndarray,
    timeline: pd.DatetimeIndex,
    stock_codes: Sequence[str],
    column_name: str,
) -> pd.DataFrame:
    wide = pd.DataFrame(matrix.T, index=timeline, columns=stock_codes)
    long = wide.stack(dropna=False).rename(column_name).to_frame()
    long.index = long.index.set_names(["date", "stock_code"])
    return long.sort_index()


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, compression="zstd")
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_config(config: PITPreprocessConfig) -> tuple[str, str, str]:
    cohort, benchmark, benchmark_permno = _cohort_metadata(config.cohort)
    dates = [
        pd.Timestamp(config.warmup_start),
        pd.Timestamp(config.start_date),
        pd.Timestamp(config.end_date),
        pd.Timestamp(config.label_tail_end),
    ]
    if dates != sorted(dates):
        raise ValueError(
            "Expected warmup_start <= start_date <= end_date <= label_tail_end"
        )
    if config.target_window not in config.label_windows:
        raise ValueError("target_window must be included in label_windows")
    if config.beta_lookback_days < 1 or config.beta_min_observations < 1:
        raise ValueError("Beta lookback and minimum observations must be positive")
    return cohort, benchmark, benchmark_permno


def _validate_outputs(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    weights: pd.DataFrame,
    universe: pd.DataFrame,
) -> dict[str, object]:
    if not (
        features.index.equals(targets.index)
        and features.index.equals(weights.index)
        and features.index.equals(universe.index)
    ):
        raise AssertionError("Feature, target, weight, and universe indices differ")
    if not features.index.is_unique or not features.index.is_monotonic_increasing:
        raise AssertionError("Output index must be unique and sorted")
    if targets.isna().any().any() or weights.isna().any().any():
        raise AssertionError("Target and weight outputs must not contain NaN")
    if not set(np.unique(weights.to_numpy())).issubset({0.0, 1.0}):
        raise AssertionError("Weights must be binary")
    if not universe["in_universe"].eq(1.0).all():
        raise AssertionError("Sparse universe output may contain only active rows")

    dates = features.index.get_level_values("date")
    daily_members = universe["in_universe"].groupby(level="date").sum()
    weighted_by_year = weights["w"].groupby(dates.year).sum().astype(int)
    return {
        "panel_rows": int(len(features)),
        "asset_count": int(
            features.index.get_level_values("stock_code").nunique()
        ),
        "date_min": str(dates.min()),
        "date_max": str(dates.max()),
        "observed_ohlcv_rows": int(features.notna().all(axis=1).sum()),
        "weighted_target_rows": int(weights["w"].sum()),
        "daily_members_min": int(daily_members.min()),
        "daily_members_median": float(daily_members.median()),
        "daily_members_max": int(daily_members.max()),
        "weighted_rows_by_year": {
            str(year): int(value) for year, value in weighted_by_year.items()
        },
    }


def preprocess(config: PITPreprocessConfig) -> dict[str, object]:
    cohort, benchmark, benchmark_permno = _validate_config(config)
    bundle_dir = Path(config.bundle_dir).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    warmup_start = pd.Timestamp(config.warmup_start)
    start_date = pd.Timestamp(config.start_date)
    end_date = pd.Timestamp(config.end_date)
    tail_end = pd.Timestamp(config.label_tail_end)

    links = read_membership(bundle_dir, cohort, warmup_start, end_date)
    stock_codes = sorted(links["stock_code"].unique(), key=int)
    member_prices = _read_price_sources(
        bundle_dir,
        "prices",
        config.adjust_crsp_prices,
    )
    member_prices = member_prices.loc[
        member_prices.index.get_level_values("stock_code").isin(stock_codes)
    ]
    benchmark_prices = _read_price_sources(
        bundle_dir,
        "benchmarks",
        config.adjust_crsp_prices,
    )
    try:
        benchmark_frame = benchmark_prices.xs(
            benchmark_permno,
            level="stock_code",
        )
    except KeyError as exc:
        raise ValueError(
            f"Benchmark {benchmark} (PERMNO {benchmark_permno}) is absent from "
            "the benchmark raw-data files"
        ) from exc

    calculation_timeline = _daily_grid(warmup_start, tail_end)
    output_timeline = _daily_grid(start_date, end_date)
    active_index = build_active_index(links, start_date, end_date)
    features = member_prices.reindex(active_index)[OHLCV_COLUMNS].astype(np.float32)

    return_frames = build_return_frames(
        member_prices,
        stock_codes,
        calculation_timeline,
        config.label_windows,
    )
    adjusted, validity = calculate_beta_adjusted_returns(
        return_frames,
        benchmark_frame.reindex(calculation_timeline),
        config.label_windows,
        lookback_days=config.beta_lookback_days,
        min_observations=config.beta_min_observations,
    )
    target_idx = list(config.label_windows).index(config.target_window)
    targets = _matrix_to_long(
        adjusted[:, :, target_idx],
        calculation_timeline,
        stock_codes,
        f"return{config.target_window}",
    ).reindex(active_index)
    weights = _matrix_to_long(
        validity[:, :, target_idx],
        calculation_timeline,
        stock_codes,
        "w",
    ).reindex(active_index)
    universe = pd.DataFrame(
        {"in_universe": np.ones(len(active_index), dtype=np.float32)},
        index=active_index,
    )
    targets = targets.astype(np.float32)
    weights = weights.astype(np.float32)
    output_audit = _validate_outputs(features, targets, weights, universe)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "features": output_dir / "olhcv_parquet.parquet",
        "targets": output_dir / "beta_adjusted_return_parquet.parquet",
        "weights": output_dir / "w_parquet.parquet",
        "label_availability": output_dir / "label_available_on.parquet",
        "label_calendar": output_dir / "label_calendar.parquet",
        "universe": output_dir / "universe_parquet.parquet",
        "membership_intervals": output_dir / "membership_intervals.parquet",
        "benchmark": output_dir / f"{benchmark.lower()}-1d.csv",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        existing.append(str(manifest_path))
    if existing and not config.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing outputs; pass --overwrite: "
            + ", ".join(existing)
        )

    _atomic_parquet(features, paths["features"])
    _atomic_parquet(targets, paths["targets"])
    _atomic_parquet(weights, paths["weights"])
    maturity = pd.Series(calculation_timeline, index=calculation_timeline,
                         name="available_on").shift(-config.target_window)
    _atomic_parquet(maturity.to_frame(), paths["label_availability"])
    _atomic_parquet(pd.DataFrame({"date": calculation_timeline}), paths["label_calendar"])
    _atomic_parquet(universe, paths["universe"])
    membership_output_columns = [
        "index_cohort",
        "membership_identifier",
        "source_ticker",
        "start_date",
        "end_date",
        "permno",
        "stock_code",
        "mapping_method",
        "mapping_status",
        "confidence",
        "validity_kind",
    ]
    _atomic_parquet(
        links[membership_output_columns],
        paths["membership_intervals"],
    )

    benchmark_output = benchmark_frame.reindex(output_timeline)[OHLCV_COLUMNS]
    benchmark_output = benchmark_output.reset_index().rename(
        columns={"date": "datetime"}
    )
    benchmark_output.insert(1, "symbol", benchmark)
    _atomic_csv(benchmark_output, paths["benchmark"])

    manifest: dict[str, object] = {
        "format_version": 1,
        "config": asdict(config),
        "resolved_cohort": cohort,
        "benchmark": benchmark,
        "source_warning": (
            "The membership mappings are candidate identifiers, not proof of an "
            "authoritative as-known historical mapping. CRSP cumulative adjustment "
            "factors are also ex-post data products."
        ),
        "output_audit": output_audit,
        "files": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for name, path in paths.items()
        },
        "calculation_contract": {
            "feature_panel": "adjusted OHLCV restricted to dated membership",
            "forward_returns": "close.shift(-window) / close - 1",
            "market_return_clip": [-0.3, 0.3],
            "beta": (
                "LinearRegression slope updated monthly using the preceding "
                f"{config.beta_lookback_days} stamped return rows"
            ),
            "target": (
                f"return{config.target_window} - beta * benchmark_return"
            ),
            "target_clip": [-0.3, 0.3],
            "w": "binary validity of the unfilled target on active PIT rows",
        },
    }
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary_manifest, manifest_path)
    return manifest


def _label_windows(value: str) -> tuple[int, ...]:
    try:
        windows = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "label windows must be comma-separated integers"
        ) from exc
    if not windows or any(window < 1 for window in windows):
        raise argparse.ArgumentTypeError("label windows must be positive integers")
    return windows


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        required=True,
        help="Directory containing the raw files documented in data_preprocess/PIT/README.md",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--cohort",
        required=True,
        help="QQQ/NASDAQ-100 or SPY/S&P-500",
    )
    parser.add_argument("--warmup-start", default="2004-01-01")
    parser.add_argument("--start-date", default="2005-01-01")
    parser.add_argument("--end-date", default="2025-10-31")
    parser.add_argument("--label-tail-end", default="2025-11-07")
    parser.add_argument(
        "--label-windows",
        type=_label_windows,
        default=(1, 3, 5, 10),
    )
    parser.add_argument("--target-window", type=int, default=5)
    parser.add_argument("--beta-lookback-days", type=int, default=252)
    parser.add_argument("--beta-min-observations", type=int, default=20)
    parser.add_argument(
        "--no-adjust-crsp-prices",
        action="store_false",
        dest="adjust_crsp_prices",
        help="Keep raw CRSP price levels instead of applying adjustment factors",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = preprocess(PITPreprocessConfig(**vars(args)))
    print(json.dumps(manifest["output_audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
