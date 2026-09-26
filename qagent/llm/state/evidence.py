from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Dict, Iterable, List, Optional, Tuple


_MISSING = object()


_OBSERVATION_ALPHA_STRENGTH_METRICS = {
    "ic_mean",
    "icir",
    "rankic_mean",
    "rankicir",
    "spread_mean",
    "spread_pos_rate",
}
_OBSERVATION_VALID_STABILITY_METRICS = {
    "rolling_rankic_std",
    "rolling_ic_std",
}
_OBSERVATION_VALID_DISTRIBUTION_METRICS = {
    "daily_mean_of_cross_sectional_std",
    "daily_mean_of_cross_sectional_skew",
    "daily_mean_of_cross_sectional_kurtosis",
    "daily_mean_of_cross_sectional_positive_ratio",
}
_OBSERVATION_VALID_REGIME_GAP_METRICS = {
    "rankic_highlowvol_gap",
    "ic_highlowvol_gap",
    "rankic_updown_gap",
    "ic_updown_gap",
}
_BRACKET_INDEX_RE = re.compile(r"\[(\d+)\]")


def _path_parts(path: str) -> List[str]:

    normalized = _BRACKET_INDEX_RE.sub(r".\1", str(path or "").strip())
    return [part for part in normalized.split(".") if part]


def get_value_at_path(payload: Any, path: str) -> Tuple[bool, Any]:

    node = payload
    for part in _path_parts(path):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
            continue
        if (
            isinstance(node, Sequence)
            and not isinstance(node, (str, bytes, bytearray))
            and part.isdigit()
        ):
            index = int(part)
            if index < len(node):
                node = node[index]
                continue
            return False, None
        return False, None
    return True, node


def flatten_metric_schema(metric_schema: Dict[str, Any]) -> List[Dict[str, Any]]:

    flattened: List[Dict[str, Any]] = []

    def visit(node: Any, parts: List[str]) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                visit(value, parts + [str(key)])
            return
        if isinstance(node, (list, tuple)):
            return
        if node is None or isinstance(node, (str, int, float, bool)):
            value = node
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            flattened.append({"metric_path": ".".join(parts), "value": value})

    visit(metric_schema or {}, [])
    return [
        item
        for item in flattened
        if ".date_range." not in item["metric_path"]
        and not item["metric_path"].endswith("date_range")
    ]


def build_observation_metric_view(metric_schema: Dict[str, Any]) -> Dict[str, Any]:

    selected: List[Dict[str, Any]] = []

    for item in flatten_metric_schema(metric_schema):
        path = item["metric_path"]
        parts = path.split(".")
        if path.startswith("summary_scores_across_splits_for_validset."):
            selected.append(item)
            continue
        if path.startswith("cross_split_summary."):
            selected.append(item)
            continue
        if len(parts) < 4 or parts[0] != "splits":
            continue

        subset = parts[2]
        block = parts[3]
        metric_name = parts[-1]
        if (
            subset in {"train", "valid"}
            and block == "alpha_strength"
            and metric_name in _OBSERVATION_ALPHA_STRENGTH_METRICS
        ):
            selected.append(item)
            continue
        if subset == "gap" and block == "alpha_gap":
            selected.append(item)
            continue
        if subset != "valid":
            continue
        if block == "alpha_purity" and metric_name == "beta_exposure":
            selected.append(item)
        elif block == "stability" and metric_name in _OBSERVATION_VALID_STABILITY_METRICS:
            selected.append(item)
        elif (
            block == "yhat_distribution"
            and metric_name in _OBSERVATION_VALID_DISTRIBUTION_METRICS
        ):
            selected.append(item)
        elif (
            block == "regime_shift"
            and len(parts) >= 6
            and parts[4] == "regime_gap"
            and metric_name in _OBSERVATION_VALID_REGIME_GAP_METRICS
        ):
            selected.append(item)

    view: Dict[str, Any] = {}
    for item in selected:
        node = view
        parts = item["metric_path"].split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = item["value"]
    return view


def build_metric_planner_catalog(metric_schema: Dict[str, Any]) -> List[Dict[str, Any]]:

    compact_paths = {
        item["metric_path"]
        for item in flatten_metric_schema(build_observation_metric_view(metric_schema))
    }
    selected: List[Dict[str, Any]] = []
    for item in flatten_metric_schema(metric_schema):
        path = item["metric_path"]
        parts = path.split(".")
        if path in compact_paths:
            selected.append(item)
            continue
        if (
            len(parts) >= 5
            and parts[0] == "splits"
            and parts[2] == "train"
            and parts[3] in {"yhat_distribution", "stability"}
        ):
            selected.append(item)
    return selected


def normalize_observation_evidence(
    evidence: Any,
    metric_schema: Dict[str, Any],
) -> List[Dict[str, Any]]:

    normalized: List[Dict[str, Any]] = []
    seen = set()
    for item in evidence if isinstance(evidence, list) else []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("metric_path", "")).strip()
        if not path or path in seen:
            continue
        found, value = get_value_at_path(metric_schema, path)
        if not found or isinstance(value, (dict, list, tuple)):
            continue
        seen.add(path)
        normalized.append(
            {
                "evidence_id": f"schema:{path}",
                "metric_path": path,
                "value": value,
                "interpretation": str(item.get("interpretation", "")).strip(),
            }
        )
    return normalized


def resolve_schema_evidence(
    metric_schema: Dict[str, Any],
    metric_paths: Iterable[str],
) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    seen = set()
    for raw_path in metric_paths or []:
        path = str(raw_path or "").strip()
        if not path or path in seen:
            continue
        found, value = get_value_at_path(metric_schema, path)
        if not found or isinstance(value, (dict, list, tuple)):
            continue
        seen.add(path)
        resolved.append(
            {
                "evidence_id": f"schema:{path}",
                "source": "metric_schema",
                "metric_path": path,
                "value": value,
            }
        )
    return resolved


def _compare(actual: Any, operator: str, expected: Any) -> Any:
    if operator == "exists":
        return actual is not _MISSING
    if actual is _MISSING:
        return None
    try:
        if operator == "eq":
            return actual == expected
        if operator == "ne":
            return actual != expected
        if operator == "gt":
            return actual > expected
        if operator == "gte":
            return actual >= expected
        if operator == "lt":
            return actual < expected
        if operator == "lte":
            return actual <= expected
        if operator == "contains":
            if isinstance(actual, Mapping) and isinstance(expected, Mapping):
                return all(
                    key in actual and actual[key] == value
                    for key, value in expected.items()
                )
            if (
                isinstance(actual, Sequence)
                and not isinstance(actual, (str, bytes, bytearray))
                and isinstance(expected, Sequence)
                and not isinstance(expected, (str, bytes, bytearray))
            ):
                return all(value in actual for value in expected)
            return expected in actual
        if operator == "in":
            return actual in expected
    except (TypeError, ValueError):
        return None
    return None


def validate_factual_premises(
    premises: List[Dict[str, Any]],
    experiment_snapshot: Dict[str, Any],
    observation: Dict[str, Any],
    metric_schema: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    sources = {
        "experiment_snapshot": experiment_snapshot,
        "observation": observation,
    }
    observation_metric_paths = {
        item.get("metric_path")
        for item in observation.get("evidence", [])
        if isinstance(item, dict) and item.get("metric_path")
    }
    results: List[Dict[str, Any]] = []
    for index, premise in enumerate(premises or [], start=1):
        premise_id = str(premise.get("premise_id") or f"P{index}")
        source_name = str(premise.get("source", "")).strip().lower()
        path = str(premise.get("path", "")).strip()
        operator = str(premise.get("operator", "")).strip().lower()
        expected = premise.get("expected")
        source = sources.get(source_name)
        found, actual = get_value_at_path(source, path) if source is not None else (False, None)
        resolved_source = source_name
        if (
            not found
            and source_name == "observation"
            and metric_schema
            and path.removeprefix("metric_schema.") in observation_metric_paths
        ):
            schema_path = path.removeprefix("metric_schema.")
            found, actual = get_value_at_path(metric_schema, schema_path)
            if found:
                resolved_source = "metric_schema_fallback"
        compared = _compare(actual if found else _MISSING, operator, expected)
        status = "supported" if compared is True else "refuted" if compared is False else "unresolved"
        results.append(
            {
                "premise_id": premise_id,
                "fact": str(premise.get("fact", "")).strip(),
                "source": source_name,
                "resolved_source": resolved_source if found else None,
                "path": path,
                "operator": operator,
                "expected": expected,
                "actual": actual if found else None,
                "status": status,
            }
        )
    return results
