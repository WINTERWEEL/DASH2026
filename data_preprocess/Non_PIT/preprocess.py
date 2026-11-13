"""Preprocess daily per-asset CSV files into DASH parquet inputs.

The converter builds aligned OHLCV features, forward-return targets adjusted
by a trailing monthly beta, and binary target-validity weights. It supports the
QQQ1d, SPY1d, and crypto1d layouts documented in this directory's README.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
REQUIRED_COLUMNS = ["datetime", *OHLCV_COLUMNS]


@dataclass(frozen=True)
class DatasetSpec:
    kind: str
    default_start: str
    default_end: str
    benchmark_symbol: str
    benchmark_output_name: str


DATASET_SPECS = {
    "qqq1d": DatasetSpec(
        kind="equity",
        default_start="2005-01-01",
        default_end="2025-10-31",
        benchmark_symbol="QQQ",
        benchmark_output_name="qqq-1d.csv",
    ),
    "spy1d": DatasetSpec(
        kind="equity",
        default_start="2000-07-01",
        default_end="2025-10-31",
        benchmark_symbol="SPY",
        benchmark_output_name="spy-1d.csv",
    ),
    "crypto1d": DatasetSpec(
        kind="crypto",
        default_start="2020-01-01",
        default_end="2025-10-20",
        benchmark_symbol="BTC",
        benchmark_output_name="btc_market_1d.csv",
    ),
}


@dataclass(frozen=True)
class PreprocessConfig:
    dataset: str
    input_dir: str
    output_dir: str
    benchmark_file: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    source_timezone: str = "America/New_York"
    label_horizon: int = 5
    beta_lookback: int = 252
    beta_min_observations: int = 20
    market_return_clip: float | None = 0.3
    target_clip: float | None = 0.3
    overwrite: bool = False


@dataclass(frozen=True)
class ResolvedConfig:
    dataset: str
    kind: str
    input_dir: Path
    output_dir: Path
    benchmark_file: Path
    benchmark_symbol: str
    benchmark_output_name: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    source_timezone: str
    label_horizon: int
    beta_lookback: int
    beta_min_observations: int
    market_return_clip: float | None
    target_clip: float | None
    overwrite: bool


def resolve_config(config: PreprocessConfig) -> ResolvedConfig:
    dataset = config.dataset.strip().lower()
    if dataset not in DATASET_SPECS:
        choices = ", ".join(DATASET_SPECS)
        raise ValueError(f"Unknown dataset {config.dataset!r}; expected: {choices}")
    spec = DATASET_SPECS[dataset]
    input_dir = Path(config.input_dir).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    if config.benchmark_file:
        benchmark_file = Path(config.benchmark_file).expanduser().resolve()
    elif spec.kind == "crypto":
        benchmark_file = input_dir / "btc-1d.csv"
    else:
        raise ValueError(f"--benchmark-file is required for {dataset}")

    start_date = pd.Timestamp(config.start_date or spec.default_start)
    end_date = pd.Timestamp(config.end_date or spec.default_end)
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    if config.label_horizon < 1:
        raise ValueError("label_horizon must be positive")
    if config.beta_lookback < 2:
        raise ValueError("beta_lookback must be at least 2")
    if not 2 <= config.beta_min_observations <= config.beta_lookback:
        raise ValueError(
            "beta_min_observations must be between 2 and beta_lookback"
        )
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not benchmark_file.is_file():
        raise FileNotFoundError(f"Benchmark CSV does not exist: {benchmark_file}")

    return ResolvedConfig(
        dataset=dataset,
        kind=spec.kind,
        input_dir=input_dir,
        output_dir=output_dir,
        benchmark_file=benchmark_file,
        benchmark_symbol=spec.benchmark_symbol,
        benchmark_output_name=spec.benchmark_output_name,
        start_date=start_date,
        end_date=end_date,
        source_timezone=config.source_timezone,
        label_horizon=config.label_horizon,
        beta_lookback=config.beta_lookback,
        beta_min_observations=config.beta_min_observations,
        market_return_clip=config.market_return_clip,
        target_clip=config.target_clip,
        overwrite=config.overwrite,
    )


def _symbol_from_path(path: Path) -> str:
    suffix = "-1d.csv"
    if not path.name.lower().endswith(suffix):
        raise ValueError(f"Expected a {suffix} filename, got {path.name}")
    return path.name[: -len(suffix)].upper()


def _canonical_crypto_dates(
    values: pd.Series,
    source_timezone: str,
) -> pd.DatetimeIndex:
    """Map New York display times for UTC-midnight bars to UTC dates."""
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            source_timezone,
            ambiguous="raise",
            nonexistent="raise",
        )
    else:
        timestamps = timestamps.dt.tz_convert(source_timezone)
    dates = timestamps.dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    return pd.DatetimeIndex(dates, name="date")


def _canonical_equity_dates(values: pd.Series) -> pd.DatetimeIndex:
    """Store daily equity bars at the hour-floored 09:00 timestamp."""
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is not None:
        timestamps = timestamps.dt.tz_convert(
            "America/New_York"
        ).dt.tz_localize(None)
    dates = timestamps.dt.normalize() + pd.Timedelta(hours=9)
    return pd.DatetimeIndex(dates, name="date")


def _canonical_dates(
    values: pd.Series,
    kind: str,
    source_timezone: str,
) -> pd.DatetimeIndex:
    if kind == "crypto":
        return _canonical_crypto_dates(values, source_timezone)
    return _canonical_equity_dates(values)


def build_timeline(config: ResolvedConfig) -> pd.DatetimeIndex:
    if config.kind == "crypto":
        dates = pd.date_range(config.start_date, config.end_date, freq="D")
    else:
        dates = pd.bdate_range(config.start_date, config.end_date)
        dates = dates + pd.Timedelta(hours=9)
    return pd.DatetimeIndex(dates, name="date")


def _read_market_csv(
    path: Path,
    config: ResolvedConfig,
    dates: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, int]:
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: input is empty")

    for column in OHLCV_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.index = _canonical_dates(
        frame["datetime"],
        config.kind,
        config.source_timezone,
    )
    duplicate_count = int(frame.index.duplicated(keep="last").sum())
    if duplicate_count:
        frame = frame.loc[~frame.index.duplicated(keep="last")]
    frame = frame.loc[
        (frame.index >= dates.min()) & (frame.index <= dates.max()),
        OHLCV_COLUMNS,
    ]
    return frame.sort_index().astype(np.float64), duplicate_count


def read_asset_files(
    config: ResolvedConfig,
    dates: pd.DatetimeIndex,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    paths = sorted(config.input_dir.glob("*-1d.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No *-1d.csv files found under {config.input_dir}"
        )

    frames: dict[str, pd.DataFrame] = {}
    duplicate_rows_removed = 0
    rows_in_range = 0
    rows_with_complete_ohlcv = 0
    for path in paths:
        symbol = _symbol_from_path(path)
        if symbol in frames:
            raise ValueError(f"Duplicate symbol inferred from filenames: {symbol}")
        frame, duplicates = _read_market_csv(path, config, dates)
        frames[symbol] = frame
        duplicate_rows_removed += duplicates
        rows_in_range += len(frame)
        rows_with_complete_ohlcv += int(frame.notna().all(axis=1).sum())

    audit = {
        "source_file_count": len(paths),
        "asset_count": len(frames),
        "rows_in_requested_range": rows_in_range,
        "rows_with_complete_ohlcv": rows_with_complete_ohlcv,
        "duplicate_rows_removed": duplicate_rows_removed,
    }
    return frames, audit


def build_feature_panel(
    frames: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for symbol in sorted(frames):
        frame = frames[symbol].reindex(dates)[OHLCV_COLUMNS].astype(np.float32)
        frame["stock_code"] = symbol
        parts.append(frame.reset_index().set_index(["date", "stock_code"]))
    return pd.concat(parts).sort_index()


def build_close_panel(
    frames: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    return pd.DataFrame(
        {symbol: frame["close"].reindex(dates) for symbol, frame in frames.items()},
        index=dates,
        dtype=np.float64,
    ).sort_index(axis=1)


def _rolling_pairwise_beta(
    asset_returns: pd.Series,
    market_returns: pd.Series,
    lookback: int,
    min_observations: int,
) -> pd.Series:
    """Compute OLS slopes using rows before the current stamped return."""
    valid = (
        asset_returns.notna()
        & market_returns.notna()
        & np.isfinite(asset_returns)
        & np.isfinite(market_returns)
    )
    x_values = market_returns.where(valid)
    y_values = asset_returns.where(valid)
    count = valid.astype(np.float64).rolling(lookback, min_periods=1).sum()
    sum_x = x_values.rolling(lookback, min_periods=1).sum()
    sum_y = y_values.rolling(lookback, min_periods=1).sum()
    sum_xx = x_values.pow(2).rolling(lookback, min_periods=1).sum()
    sum_xy = x_values.mul(y_values).rolling(lookback, min_periods=1).sum()
    covariance_numerator = sum_xy - sum_x.mul(sum_y).div(count)
    variance_numerator = sum_xx - sum_x.pow(2).div(count)
    beta = covariance_numerator.div(
        variance_numerator.where(variance_numerator > 1e-18)
    )
    return beta.where(count >= min_observations).shift(1)


def _monthly_beta(beta: pd.Series) -> pd.Series:
    periods = beta.index.to_period("M")
    first_date = np.r_[True, periods[1:] != periods[:-1]]
    return beta.where(first_date).ffill()


def calculate_targets(
    close: pd.DataFrame,
    benchmark_close: pd.Series,
    config: ResolvedConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    forward_returns = close.shift(-config.label_horizon).div(close).sub(1.0)
    market_return = (
        benchmark_close.shift(-config.label_horizon).div(benchmark_close).sub(1.0)
    )
    if config.market_return_clip is not None:
        market_return = market_return.clip(
            -config.market_return_clip,
            config.market_return_clip,
        )

    beta_panel = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for symbol in close.columns:
        daily_beta = _rolling_pairwise_beta(
            forward_returns[symbol],
            market_return,
            lookback=config.beta_lookback,
            min_observations=config.beta_min_observations,
        )
        beta_panel[symbol] = _monthly_beta(daily_beta)

    targets = forward_returns.sub(beta_panel.mul(market_return, axis=0))
    if config.target_clip is not None:
        targets = targets.clip(-config.target_clip, config.target_clip)
    finite = np.isfinite(targets)
    weights = finite.astype(np.float32)
    targets = targets.where(finite, 0.0).astype(np.float32)
    return targets, weights


def _wide_to_long(frame: pd.DataFrame, column_name: str) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [frame.index, frame.columns.astype(str)],
        names=["date", "stock_code"],
    )
    return pd.DataFrame(
        {column_name: frame.to_numpy().reshape(-1)},
        index=index,
    )


def validate_outputs(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    weights: pd.DataFrame,
    dates: pd.DatetimeIndex,
    asset_count: int,
    label_horizon: int,
) -> dict[str, object]:
    if not (
        features.index.equals(targets.index)
        and features.index.equals(weights.index)
    ):
        raise AssertionError("Feature, target, and weight indices are not identical")
    if not features.index.is_unique or not features.index.is_monotonic_increasing:
        raise AssertionError("Output index must be unique and sorted")
    if list(features.columns) != OHLCV_COLUMNS:
        raise AssertionError("Unexpected feature columns")
    if list(targets.columns) != [f"return{label_horizon}"]:
        raise AssertionError("Unexpected target column")
    if list(weights.columns) != ["w"]:
        raise AssertionError("Unexpected weight column")
    if len(features) != len(dates) * asset_count:
        raise AssertionError("Output is not a complete date-by-asset panel")
    if targets.isna().any().any() or weights.isna().any().any():
        raise AssertionError("Target and weight outputs must not contain NaN")
    if not np.isfinite(targets.to_numpy()).all():
        raise AssertionError("Target output contains non-finite values")
    if not set(np.unique(weights.to_numpy())).issubset({0.0, 1.0}):
        raise AssertionError("Weights must be binary")

    index_dates = features.index.get_level_values("date")
    weighted_by_year = (
        weights["w"].groupby(index_dates.year).sum().astype(int).to_dict()
    )
    return {
        "panel_rows": int(len(features)),
        "asset_count": int(asset_count),
        "date_min": str(index_dates.min()),
        "date_max": str(index_dates.max()),
        "observed_feature_rows": int(features.notna().all(axis=1).sum()),
        "weighted_target_rows": int(weights["w"].sum()),
        "weighted_rows_by_year": {
            str(year): int(value) for year, value in weighted_by_year.items()
        },
    }


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, compression="zstd")
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_json(value: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def preprocess(config: PreprocessConfig) -> dict[str, object]:
    resolved = resolve_config(config)
    dates = build_timeline(resolved)
    frames, source_audit = read_asset_files(resolved, dates)
    benchmark, benchmark_duplicates = _read_market_csv(
        resolved.benchmark_file,
        resolved,
        dates,
    )
    if benchmark["close"].notna().sum() == 0:
        raise ValueError("Benchmark has no valid close observations in the date range")

    features = build_feature_panel(frames, dates)
    close = build_close_panel(frames, dates)
    target_wide, weight_wide = calculate_targets(
        close,
        benchmark["close"].reindex(dates),
        resolved,
    )
    targets = _wide_to_long(
        target_wide,
        f"return{resolved.label_horizon}",
    )
    weights = _wide_to_long(weight_wide, "w")
    output_audit = validate_outputs(
        features,
        targets,
        weights,
        dates,
        len(frames),
        resolved.label_horizon,
    )

    resolved.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "features": resolved.output_dir / "olhcv_parquet.parquet",
        "targets": resolved.output_dir / "beta_adjusted_return_parquet.parquet",
        "weights": resolved.output_dir / "w_parquet.parquet",
        "label_availability": resolved.output_dir / "label_available_on.parquet",
        "label_calendar": resolved.output_dir / "label_calendar.parquet",
        "benchmark": resolved.output_dir / resolved.benchmark_output_name,
        "manifest": resolved.output_dir / "manifest.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not resolved.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing outputs; pass --overwrite: "
            + ", ".join(existing)
        )

    _atomic_parquet(features, paths["features"])
    _atomic_parquet(targets, paths["targets"])
    _atomic_parquet(weights, paths["weights"])
    maturity = pd.Series(dates, index=dates, name="available_on").shift(-resolved.label_horizon)
    _atomic_parquet(maturity.to_frame(), paths["label_availability"])
    _atomic_parquet(pd.DataFrame({"date": dates}), paths["label_calendar"])
    benchmark_output = benchmark.reindex(dates).reset_index()
    benchmark_output.insert(1, "symbol", resolved.benchmark_symbol)
    benchmark_output = benchmark_output.rename(columns={"date": "datetime"})
    _atomic_csv(benchmark_output, paths["benchmark"])

    resolved_summary = {
        "dataset": resolved.dataset,
        "kind": resolved.kind,
        "input_dir": str(resolved.input_dir),
        "output_dir": str(resolved.output_dir),
        "benchmark_file": str(resolved.benchmark_file),
        "benchmark_symbol": resolved.benchmark_symbol,
        "start_date": str(resolved.start_date.date()),
        "end_date": str(resolved.end_date.date()),
        "source_timezone": resolved.source_timezone,
        "label_horizon": resolved.label_horizon,
        "beta_lookback": resolved.beta_lookback,
        "beta_min_observations": resolved.beta_min_observations,
        "market_return_clip": resolved.market_return_clip,
        "target_clip": resolved.target_clip,
    }
    manifest: dict[str, object] = {
        "format_version": 1,
        "requested_config": asdict(config),
        "resolved_config": resolved_summary,
        "source_audit": {
            **source_audit,
            "benchmark_file": resolved.benchmark_file.name,
            "benchmark_duplicate_rows_removed": benchmark_duplicates,
        },
        "output_audit": output_audit,
        "files": {name: str(path) for name, path in paths.items()},
        "target_definition": (
            f"asset forward {resolved.label_horizon}-day return minus monthly "
            f"trailing-{resolved.beta_lookback}-row beta times the "
            f"{resolved.benchmark_symbol} forward return"
        ),
        "notes": [
            "Targets use raw asset and benchmark returns; no risk-free-rate "
            "series is applied.",
            "No dated historical index membership is applied; results may be "
            "subject to survivorship bias.",
        ],
    }
    _atomic_json(manifest, paths["manifest"])
    return manifest


def _optional_float(value: str) -> float | None:
    if value.lower() in {"none", "null", "off"}:
        return None
    return float(value)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASET_SPECS), required=True)
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing one *-1d.csv file per asset",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--benchmark-file",
        help="Required for QQQ1d/SPY1d; crypto1d defaults to INPUT_DIR/btc-1d.csv",
    )
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--source-timezone", default="America/New_York")
    parser.add_argument("--label-horizon", type=int, default=5)
    parser.add_argument("--beta-lookback", type=int, default=252)
    parser.add_argument("--beta-min-observations", type=int, default=20)
    parser.add_argument("--market-return-clip", type=_optional_float, default=0.3)
    parser.add_argument("--target-clip", type=_optional_float, default=0.3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = preprocess(PreprocessConfig(**vars(args)))
    print(json.dumps(manifest["output_audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
