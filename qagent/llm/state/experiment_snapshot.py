from __future__ import annotations

import ast
import csv
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import yaml

from qagent.data.pit import pit_prompt_context


_INDEX_COLUMNS = {"date", "datetime", "stock_code", "symbol", "__index_level_0__"}
_TRAINER_SNAPSHOT_KEYS = (
    "target_transform",
    "loss_fn",
    "max_epoch",
    "batch_size",
    "earlystop_config",
)


def _deduplicate(values: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        normalized = str(value).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def _read_yaml_mapping(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _load_effective_config(state: Any) -> Dict[str, Any]:
    candidates = [
        os.path.join(str(getattr(state, "save_path", "") or ""), "config.runtime.yaml"),
        os.path.join(str(getattr(state, "code_path", "") or ""), "config.yaml"),
        str(getattr(state, "config_path", "") or ""),
    ]
    for path in candidates:
        config = _read_yaml_mapping(path)
        if config:
            return config
    return {}


def _read_parquet_value_columns(path: Optional[str]) -> List[str]:
    if not path or not os.path.isfile(path):
        return []
    try:
        import pyarrow.parquet as pq

        names = pq.read_schema(path).names
    except (ImportError, OSError, ValueError):
        return []
    return [name for name in names if name not in _INDEX_COLUMNS]


def _read_index_feature_columns(path: Optional[str]) -> List[str]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            columns = next(csv.reader(f), [])
    except (OSError, csv.Error):
        return []

    renamed = []
    for column in columns:
        normalized = str(column).strip()
        if normalized in _INDEX_COLUMNS:
            continue
        if normalized in {"open", "high", "low", "close", "volume"}:
            normalized = f"market_{normalized}"
        renamed.append(normalized)
    return _deduplicate(renamed)


def _cached_input_columns(state: Any) -> List[str]:
    state_dict = vars(state) if hasattr(state, "__dict__") else {}
    input_df = state_dict.get("input_df")
    if not isinstance(input_df, pd.DataFrame):
        return []
    return [str(column) for column in input_df.columns if str(column) not in {"y", "yhat", "w"}]


def _factor_names(active_factors: Any) -> List[str]:
    names = []
    for factor in active_factors or []:
        if isinstance(factor, dict):
            name = factor.get("name") or factor.get("factor_name") or factor.get("factor_id")
        else:
            name = getattr(factor, "name", None) or getattr(factor, "factor_id", None)
        if name:
            names.append(str(name))
    return _deduplicate(names)


def _factor_names_from_code(code_path: str, base_inputs: Iterable[str]) -> List[str]:

    if not code_path:
        return []
    candidates = [
        os.path.join(code_path, "factor.py"),
        os.path.join(code_path, "factor", "factor.py"),
    ]
    factor_path = next((path for path in candidates if os.path.isfile(path)), None)
    if factor_path is None:
        return []
    try:
        with open(factor_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=factor_path)
    except (OSError, SyntaxError, UnicodeError):
        return []

    base_input_set = {str(name) for name in base_inputs}
    names: List[str] = []
    for node in ast.walk(tree):
        targets: List[ast.AST] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for target in targets:
            if not isinstance(target, ast.Subscript):
                continue
            if not isinstance(target.value, ast.Name) or target.value.id != "out":
                continue
            key_node = target.slice
            if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                name = key_node.value
                if name not in base_input_set:
                    names.append(name)
    return _deduplicate(names)


def _infer_market_and_frequency(dataset_cfg: Dict[str, Any]) -> Dict[str, str]:
    for key in ("index_path", "x_path"):
        raw_path = str(dataset_cfg.get(key) or "")
        if not raw_path:
            continue
        candidates = [Path(raw_path).stem, Path(raw_path).parent.name]
        for candidate in candidates:
            match = re.search(r"(?i)([a-z]+)[-_]?(\d+[a-z]+)", candidate)
            if match:
                return {"market": match.group(1).upper(), "frequency": match.group(2).lower()}
    return {}


def _target_snapshot(dataset_cfg: Dict[str, Any]) -> Dict[str, Any]:
    target_columns = _read_parquet_value_columns(dataset_cfg.get("y_path"))
    configured_target = dataset_cfg.get("target_column") or dataset_cfg.get("target")
    if not target_columns and configured_target:
        target_columns = [str(configured_target)]

    snapshot: Dict[str, Any] = {"columns": target_columns}
    if len(target_columns) == 1:
        match = re.fullmatch(r"return(\d+)", target_columns[0], flags=re.IGNORECASE)
        if match:
            snapshot["horizon_days"] = int(match.group(1))
    y_path_name = Path(str(dataset_cfg.get("y_path") or "")).name.lower()
    if y_path_name:
        snapshot["beta_adjusted"] = "beta_adjusted" in y_path_name
    return snapshot


def _metric_scope(metric_schema: Dict[str, Any], state: Any) -> Dict[str, Any]:
    splits = metric_schema.get("splits") if isinstance(metric_schema, dict) else None
    if isinstance(splits, dict):
        split_names = list(splits.keys())
        available_sets = []
        for name in ("train", "valid", "test"):
            if any(isinstance(split, dict) and name in split for split in splits.values()):
                available_sets.append(name)
    else:
        split_names = list((getattr(state, "split_date_dict", None) or {}).keys())
        available_sets = ["train", "valid"] if split_names else []
    return {
        "num_splits": len(split_names),
        "split_names": split_names,
        "sets": available_sets,
    }


def build_experiment_snapshot(
    state: Any,
    metric_schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:


    effective_config = _load_effective_config(state)
    protocol_config = getattr(state, "protocol_config", None) or {}
    protocol_dataset = protocol_config.get("dataset") if isinstance(protocol_config, dict) else {}
    dataset_cfg = effective_config.get("dataset") or protocol_dataset or {}

    model_cfg = effective_config.get("model") or {}
    trainer_cfg = effective_config.get("trainer") or {}
    backend = effective_config.get("backend")
    model_snapshot = {
        "backend": backend,
        "family": model_cfg.get("family"),
        "parameters": model_cfg.get("kwargs") or {},
    }
    training_keys = (
        _TRAINER_SNAPSHOT_KEYS
        if str(backend).lower() == "dl"
        else ("target_transform",)
    )
    training_snapshot = {
        key: trainer_cfg[key]
        for key in training_keys
        if key in trainer_cfg
    }
    if training_snapshot:
        model_snapshot["training"] = training_snapshot

    x_columns = _read_parquet_value_columns(dataset_cfg.get("x_path"))
    if not x_columns:
        x_columns = _cached_input_columns(state)
    base_inputs = _deduplicate(
        x_columns + _read_index_feature_columns(dataset_cfg.get("index_path"))
    )
    generated_factor_names = _deduplicate(
        _factor_names(getattr(state, "active_factors", None))
        + _factor_names_from_code(
            str(getattr(state, "code_path", "") or ""),
            base_inputs,
        )
    )

    snapshot: Dict[str, Any] = {
        "state_id": str(getattr(state, "state_id", "") or ""),
        "task": "cross_sectional_return_prediction",
        **_infer_market_and_frequency(dataset_cfg),
        "target": _target_snapshot(dataset_cfg),
        "features": {
            "base_inputs": base_inputs,
            "generated_factor_count": len(generated_factor_names),
            "generated_factors": generated_factor_names,
        },
        "model": model_snapshot,
        "temporal_input": {
            key: dataset_cfg[key]
            for key in ("lookback_window", "dilation")
            if key in dataset_cfg
        },
        "metric_schema_scope": _metric_scope(metric_schema or {}, state),
    }
    universe_context = pit_prompt_context(dataset_cfg)
    if universe_context:
        snapshot["universe"] = universe_context
    return snapshot
