
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd


class PITDatasetError(ValueError):
    pass


def resolve_pit_config(dataset_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:

    dataset_cfg = dataset_cfg or {}
    lower = dataset_cfg.get("pit")
    upper = dataset_cfg.get("PIT")
    if lower is not None and upper is not None and lower != upper:
        raise PITDatasetError("dataset.pit and dataset.PIT disagree; configure only dataset.pit.")

    raw = lower if lower is not None else upper
    if raw is None:
        return {"enabled": False}
    if isinstance(raw, bool):
        config: Dict[str, Any] = {"enabled": raw}
    elif isinstance(raw, Mapping):
        config = dict(raw)
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise PITDatasetError("dataset.pit.enabled must be true or false.")
        config["enabled"] = enabled
    else:
        raise PITDatasetError("dataset.pit must be a boolean or mapping.")

    if not config["enabled"]:
        return {"enabled": False}

    x_path = str(dataset_cfg.get("x_path") or "")
    data_dir = Path(x_path).expanduser().parent if x_path else None
    if not config.get("universe_path") and data_dir is not None:
        config["universe_path"] = str(data_dir / "universe_parquet.parquet")
    if not config.get("membership_intervals_path") and data_dir is not None:
        candidate = data_dir / "membership_intervals.parquet"
        if candidate.is_file():
            config["membership_intervals_path"] = str(candidate)
    if not config.get("manifest_path") and data_dir is not None:
        candidate = data_dir / "manifest.json"
        if candidate.is_file():
            config["manifest_path"] = str(candidate)

    config.setdefault("entity_id", "stock_code")
    config.setdefault("membership_semantics", "dated_membership")
    config.setdefault("missing_row_semantics", "outside_daily_universe")
    config.setdefault("require_variable_universe", False)
    return config


def pit_prompt_context(dataset_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:

    config = resolve_pit_config(dataset_cfg)
    if not config["enabled"]:
        return {}
    return {
        "mode": "point_in_time",
        "panel_layout": "sparse_daily_universe",
        "entity_id": str(config["entity_id"]),
        "membership_semantics": str(config["membership_semantics"]),
        "missing_row_semantics": str(config["missing_row_semantics"]),
    }


def _load_index(path: str, label: str) -> pd.MultiIndex:
    if not path or not os.path.isfile(path):
        raise PITDatasetError(f"PIT {label} file does not exist: {path!r}")
    try:
        frame = pd.read_parquet(path, columns=[])
    except Exception as exc:
        raise PITDatasetError(f"Unable to read PIT {label} index from {path}: {exc}") from exc
    index = frame.index
    if not isinstance(index, pd.MultiIndex) or index.nlevels != 2:
        raise PITDatasetError(
            f"PIT {label} must use a two-level MultiIndex (date, stock_code)."
        )
    if list(index.names) != ["date", "stock_code"]:
        raise PITDatasetError(
            f"PIT {label} index names must be ['date', 'stock_code'], got {index.names}."
        )
    if index.has_duplicates:
        raise PITDatasetError(f"PIT {label} contains duplicate (date, stock_code) rows.")
    if not index.is_monotonic_increasing:
        raise PITDatasetError(f"PIT {label} index must be sorted.")
    if index.get_level_values("date").isna().any():
        raise PITDatasetError(f"PIT {label} contains null dates.")
    if index.get_level_values("stock_code").isna().any():
        raise PITDatasetError(f"PIT {label} contains null stock identifiers.")
    return index


def _assert_same_index(reference: pd.MultiIndex, candidate: pd.MultiIndex, label: str) -> None:
    if not reference.equals(candidate):
        missing = len(reference.difference(candidate))
        extra = len(candidate.difference(reference))
        raise PITDatasetError(
            f"PIT {label} index must exactly match x index "
            f"(missing={missing}, extra={extra})."
        )


def validate_pit_dataset(dataset_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:

    config = resolve_pit_config(dataset_cfg)
    if not config["enabled"]:
        return {"enabled": False}

    dataset_cfg = dataset_cfg or {}
    required_paths = {
        "x": dataset_cfg.get("x_path"),
        "y": dataset_cfg.get("y_path"),
        "w": dataset_cfg.get("w_path"),
        "universe": config.get("universe_path"),
    }
    missing = [label for label, path in required_paths.items() if not path]
    if missing:
        raise PITDatasetError(
            "PIT mode requires paths for: " + ", ".join(sorted(missing))
        )

    x_index = _load_index(str(required_paths["x"]), "x")
    for label in ("y", "w"):
        _assert_same_index(
            x_index,
            _load_index(str(required_paths[label]), label),
            label,
        )

    universe_path = str(required_paths["universe"])
    if not os.path.isfile(universe_path):
        raise PITDatasetError(f"PIT universe file does not exist: {universe_path!r}")
    try:
        universe = pd.read_parquet(universe_path, columns=["in_universe"])
    except Exception as exc:
        raise PITDatasetError(
            f"Unable to read PIT universe membership from {universe_path}: {exc}"
        ) from exc
    _assert_same_index(x_index, universe.index, "universe")
    membership = pd.to_numeric(universe["in_universe"], errors="coerce")
    if membership.isna().any() or not membership.eq(1).all():
        raise PITDatasetError(
            "Sparse PIT universe rows must all have in_universe=1; non-members must be absent."
        )

    dates = x_index.get_level_values("date")
    stocks = x_index.get_level_values("stock_code")
    daily_counts = pd.Series(1, index=dates).groupby(level=0, sort=False).sum()
    variable_universe = bool(daily_counts.nunique() > 1)
    if bool(config.get("require_variable_universe")) and not variable_universe:
        raise PITDatasetError(
            "dataset.pit.require_variable_universe=true, but every date has the same row count."
        )

    return {
        "enabled": True,
        "contract": pit_prompt_context(dataset_cfg),
        "rows": int(len(x_index)),
        "date_min": str(dates.min()),
        "date_max": str(dates.max()),
        "entity_count": int(stocks.nunique()),
        "daily_members_min": int(daily_counts.min()),
        "daily_members_median": float(daily_counts.median()),
        "daily_members_max": int(daily_counts.max()),
        "variable_universe_observed": variable_universe,
        "paths": {key: str(value) for key, value in required_paths.items()},
    }


__all__ = [
    "PITDatasetError",
    "pit_prompt_context",
    "resolve_pit_config",
    "validate_pit_dataset",
]
