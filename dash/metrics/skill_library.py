from __future__ import annotations

import os
import sys
import copy
import json
from typing import TYPE_CHECKING, Any
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union
import re
from numbers import Real
from dash.metrics.utils import extract_first_number
import numpy as np
import pandas as pd
import math
import scipy
import sklearn
import sklearn.metrics
import sklearn.preprocessing

from dash.metrics.metric_debugger import MetricDebugger
from dash.metrics.expression_eval import (
    DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS,
    evaluate_metric_expression,
)
from dash.metrics.operators import (
    weighted_ic,
    weighted_rank_ic,
    weighted_corr,
    valid_sample_size,
    time_mean,
    time_std,
    time_ir,
    time_tstat,
    rank_transform,
)

DEFAULT_BASE_REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "skill_registry.json")

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from dash.llm.analysis.tools import read_data

if TYPE_CHECKING:
    from dash.llm.client import OpenAILLM
    from dash.llm.embedding import EmbeddingClient


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 5:
        return np.nan
    sx, sy = np.std(x), np.std(y)
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _skew(x: np.ndarray) -> float:
    if len(x) == 0:
        return np.nan
    m, s = x.mean(), x.std()
    return float(np.mean(((x - m) / s) ** 3)) if s > 0 else np.nan


def _kurtosis(x: np.ndarray) -> float:
    if len(x) == 0:
        return np.nan
    m, s = x.mean(), x.std()
    return float(np.mean(((x - m) / s) ** 4)) if s > 0 else np.nan


def _ic_drawdown(ic: np.ndarray) -> float:
    if len(ic) == 0:
        return np.nan
    cum = np.cumsum(ic - np.mean(ic))
    peak = np.maximum.accumulate(cum)
    return float(np.max(peak - cum))


def _compute_ic_ts(
    yhat: np.ndarray, y: np.ndarray, w: np.ndarray
) -> np.ndarray:
    t_len = y.shape[0]
    ic = np.full(t_len, np.nan)
    for t in range(t_len):
        mask = (w[t] == 1) & np.isfinite(y[t]) & np.isfinite(yhat[t])
        if mask.sum() < 5:
            continue
        ic[t] = _safe_corr(yhat[t][mask], y[t][mask])
    return ic


def _compute_rank_ic(
    yhat: np.ndarray, y: np.ndarray, w: np.ndarray
) -> float:
    vals = []
    for t in range(y.shape[0]):
        mask = (w[t] == 1) & np.isfinite(y[t]) & np.isfinite(yhat[t])
        if mask.sum() < 5:
            continue
        yhat_rank = pd.Series(yhat[t][mask]).rank().to_numpy()
        y_rank = pd.Series(y[t][mask]).rank().to_numpy()
        vals.append(_safe_corr(yhat_rank, y_rank))
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def _compute_tail_ic(
    yhat: np.ndarray, y: np.ndarray, w: np.ndarray, q: float = 0.1
) -> float:
    vals = []
    for t in range(y.shape[0]):
        mask = (w[t] == 1) & np.isfinite(y[t]) & np.isfinite(yhat[t])
        if mask.sum() < 5:
            continue
        yh = yhat[t][mask]
        yt = y[t][mask]
        lo = np.quantile(yh, q)
        hi = np.quantile(yh, 1 - q)
        tail_mask = (yh <= lo) | (yh >= hi)
        if tail_mask.sum() < 5:
            continue
        vals.append(_safe_corr(yh[tail_mask], yt[tail_mask]))
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def _zero_crossing_rate(ic: np.ndarray) -> float:
    valid = ic[np.isfinite(ic)]
    if len(valid) < 2:
        return np.nan
    return float(np.mean(valid[1:] * valid[:-1] < 0))


def _compute_ic_metrics(
    yhat_df: pd.DataFrame, y_df: pd.DataFrame, w_df: pd.DataFrame
) -> Dict[str, Any]:
    yhat = yhat_df.values
    y = y_df.values
    w = w_df.values
    ic = _compute_ic_ts(yhat, y, w)
    valid = ic[np.isfinite(ic)]
    if len(valid) < 10:
        overall = {
            "mean_ic": np.nan,
            "std_ic": np.nan,
            "ic_ir": np.nan,
            "t_stat": np.nan,
            "positive_ratio": np.nan,
            "skew": np.nan,
            "kurtosis": np.nan,
            "max_drawdown": np.nan,
        }
    else:
        mean = float(valid.mean())
        std = float(valid.std())
        overall = {
            "mean_ic": mean,
            "std_ic": std,
            "ic_ir": mean / std if std > 0 else np.nan,
            "t_stat": mean / (std / np.sqrt(len(valid))) if std > 0 else np.nan,
            "positive_ratio": float(np.mean(valid > 0)),
            "skew": _skew(valid),
            "kurtosis": _kurtosis(valid),
            "max_drawdown": _ic_drawdown(valid),
        }

    temporal = {
        "zero_crossing_rate": _zero_crossing_rate(valid),
    }

    cross_sectional = {
        "effective_n": float(np.mean(np.sum(w == 1, axis=1))),
        "rank_ic": _compute_rank_ic(yhat, y, w),
        "tail_ic": _compute_tail_ic(yhat, y, w, q=0.1),
    }

    return {
        "overall": overall,
        "temporal": temporal,
        "cross_sectional": cross_sectional,
    }


@dataclass
class MetricContext:
    yhat_df: pd.DataFrame
    y_df: pd.DataFrame
    w_df: pd.DataFrame
    long_df: pd.DataFrame
    full_df: Optional[pd.DataFrame]
    dates: np.ndarray
    stocks: np.ndarray
    allow_ic: bool = True
    _metrics: Optional[Dict[str, Any]] = None
    _ic_ts: Optional[np.ndarray] = None

    def _ensure_ic_metrics(self) -> None:
        if self._metrics is not None:
            return
        if not self.allow_ic:
            raise RuntimeError(
                "IC evaluation is disabled for this context. "
                "Enable it or avoid IC-dependent skills."
            )
        self._metrics = _compute_ic_metrics(
            yhat_df=self.yhat_df, y_df=self.y_df, w_df=self.w_df
        )
        self._ic_ts = _compute_ic_ts(
            self.yhat_df.values, self.y_df.values, self.w_df.values
        )

    @property
    def metrics(self) -> Dict[str, Any]:
        self._ensure_ic_metrics()
        return self._metrics

    @property
    def ic_ts(self) -> np.ndarray:
        self._ensure_ic_metrics()
        return self._ic_ts

    def get_metric(self, path: str) -> Any:
        node: Any = self.metrics
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                raise KeyError(f"Metric path '{path}' not found.")
            node = node[key]
        return node


@dataclass
class MetricSkill:
    name: str
    tags: List[str]
    description: str
    expression: str
    whether_default: bool = False

    def validate(self) -> None:
        if not self.name:
            raise ValueError("name is required for skills.")
        if not self.expression:
            raise ValueError("expression is required for skills.")


class SkillLibrary:
    def __init__(
        self,
        manage_path: str,
        base_registry_path: Optional[str] = DEFAULT_BASE_REGISTRY_PATH,
        llm: Optional["OpenAILLM"] = None,
        embedding_model: str = "text-embedding-3-large",
        embedding_provider: Optional[str] = None,
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_api_version: Optional[str] = None,
        market_pool: str = 'QQQ',
        metric_eval_timeout_seconds: float = DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS,
        metric_debugger_timeout_seconds: Optional[float] = None,
        metric_debugger_max_attempts: int = 5,
    ) -> None:
        self.market_pool = market_pool
        self.metric_eval_timeout_seconds = metric_eval_timeout_seconds
        self.base_registry_path = base_registry_path
        self.manage_path = manage_path
        if not os.path.exists(self.manage_path):
            os.makedirs(self.manage_path, exist_ok=True)
        self.registry_path = os.path.join(self.manage_path, "skill.json")
        self._skills: Dict[str, MetricSkill] = {}
        self._load()
        self.llm = llm
        from dash.llm.embedding import EmbeddingClient
        self.embedding_client: EmbeddingClient = EmbeddingClient(
            model_name=embedding_model,
            provider=embedding_provider,
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            api_version=embedding_api_version,
        )
        self.vector_db = SkillVectorDB()
        self._vector_db_built = False
        self.metric_debugger = MetricDebugger(
            llm,
            max_attempts=metric_debugger_max_attempts,
            timeout_seconds=(
                metric_debugger_timeout_seconds
                if metric_debugger_timeout_seconds is not None
                else metric_eval_timeout_seconds
            ),
        )

    def _load(self) -> None:
        payload: Dict[str, Any] = {}
        load_paths = []
        if self.base_registry_path and os.path.exists(self.base_registry_path):
            load_paths.append(self.base_registry_path)
        elif self.base_registry_path:
            print(
                f"Base registry path {self.base_registry_path} does not exist, "
                "using managed skills only."
            )
        if os.path.exists(self.registry_path):
            managed_path = os.path.abspath(self.registry_path)
            if all(os.path.abspath(path) != managed_path for path in load_paths):
                load_paths.append(self.registry_path)
        # Managed snapshots may contain old copies of bundled skills. Keep the
        # configured base registry authoritative, while retaining custom skills.
        for load_path in reversed(load_paths):
            with open(load_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                payload.update(loaded)
        self._skills = {
            name: MetricSkill(name=name, **spec) for name, spec in payload.items()
        }

    def _build_vector_db(self) -> None:
        if self._vector_db_built:
            return
        for skill in self._skills.values():
            text = _format_skill_text(skill)
            embedding = self.embedding_client.get_embedding(text)
            if not embedding:
                continue
            self.vector_db.add(skill.name, _skill_to_dict(skill), embedding)
        self._vector_db_built = True

    def save(self) -> None:
        payload = {
            name: {
                "tags": skill.tags,
                "description": skill.description,
                "expression": skill.expression,
                "whether_default": skill.whether_default,
            }
            for name, skill in self._skills.items()
        }
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


    def get_skill(self, name: str) -> MetricSkill:
        if name not in self._skills:
            raise KeyError(f"Unknown skill: {name}")
        return self._skills[name]

    def catalog(self) -> List[Dict[str, Any]]:

        return [
            {
                "skill_id": name,
                "tags": skill.tags,
                "description": skill.description,
            }
            for name, skill in sorted(self._skills.items())
        ]

    def add_skill(self, skill: MetricSkill, overwrite: bool = False) -> None:
        skill.validate()
        if not overwrite and skill.name in self._skills:
            return
        self._skills[skill.name] = skill
        self.save()
        if self._vector_db_built:
            text = _format_skill_text(skill)
            embedding = self.embedding_client.get_embedding(text)
            if embedding:
                self.vector_db.add(skill.name, _skill_to_dict(skill), embedding)

    def check_skill_existence(self, query_skill: Dict[str, Any]) -> Dict[str, Any]:
        name = str(query_skill.get("name") or query_skill.get("metric") or "").strip()
        if name in self._skills:
            return {
                "exists": True,
                "matched_id": name,
                "reason": "Exact skill ID match.",
            }
        normalized_name = self._normalize_skill_name(name)
        normalized_matches = [
            skill_id
            for skill_id in self._skills
            if self._normalize_skill_name(skill_id) == normalized_name
        ]
        if normalized_name and len(normalized_matches) == 1:
            return {
                "exists": True,
                "matched_id": normalized_matches[0],
                "reason": "Normalized skill ID match.",
            }

        self._build_vector_db()
        if self.vector_db is None or not self.vector_db.entries:
            return {
                "exists": False,
                "reason": "Vector DB is empty or not initialized.",
            }
        if self.llm is None:
            return {
                "exists": False,
                "reason": "LLM client not initialized in SkillLibrary.",
            }
        tag = query_skill.get("tag") or query_skill.get("tags")
        description = query_skill.get("description", "")
        query_text = f"Name: {name}, Description: {description} Tag: {tag}"
        query_embedding = self.embedding_client.get_embedding(query_text)
        if query_embedding is None:
            return {
                "exists": False,
                "reason": "Embedding failed.",
            }
        candidates = self.vector_db.search(query_embedding, top_k=3)
        if not candidates or candidates[0]["score"] < 0.75:
            return {
                "exists": False,
                "reason": "No similar skills found via vector search.",
            }
        candidates_formatted = json.dumps(
            [c["data"] for c in candidates], indent=2, ensure_ascii=False
        )
        prompt = SKILL_DEDUPLICATION_PROMPT.format(
            query_name=name,
            query_description=description,
            query_expression=query_skill.get("expression", "N/A"),
            candidates_json=candidates_formatted,
        )
        response = self.llm.generate_with_context(
            system_message="",
            messages=[{"role": "user", "content": prompt}],
        )
        if hasattr(response, "__await__"):
            import asyncio
            response = asyncio.run(response)
        result = _extract_json(response)
        return {
            "exists": bool(result.get("is_match")),
            "matched_id": result.get("matched_skill_id"),
            "reason": result.get("reasoning", ""),
        }

    @staticmethod
    def _normalize_skill_name(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()

    def generate_new_skill(
        self, query_skill: Dict[str, Any], df: pd.DataFrame, max_attempts: int = 5
    ) -> Union[MetricSkill, str]:
        if self.llm is None:
            raise ValueError("LLM client not initialized in SkillLibrary.")
        name = query_skill.get("name") or query_skill.get("metric")
        tag = query_skill.get("tag") or query_skill.get("tags")
        description = query_skill.get("description", "")
        metric_description = {
            "name": name,
            "description": description,
            "tags": tag,
            "requested_columns": query_skill.get("columns") or [],
            "execution_scope": {
                "split": query_skill.get("split"),
                "date_range": query_skill.get("date_range"),
                "universe": query_skill.get("universe", self.market_pool),
            },
        }
        result = self.metric_debugger.generate_new_metric(
            metric_description,
            df,
            factor_columns=df.columns.tolist(),
        )
        if result['value'] is not None:
            skill = MetricSkill(
                    name=str(name),
                    tags=[str(tag)] if not isinstance(tag, list) else tag,
                    description=str(description),
                    expression=result['code'],
                    whether_default=False,
                )
            self.add_skill(skill, overwrite=True)
            return skill
        else:
            return result['error']

    def query(
        self,
        metrics: List[Dict[str, Any]],
        analysis_dfs: Dict[str, pd.DataFrame],
    ) -> List[Dict[str, Any]]:
        results = []
        if not analysis_dfs:
            return results
        available_splits = list(analysis_dfs.keys())
        base_split = "split_1" if "split_1" in analysis_dfs else available_splits[0]
        base_df = analysis_dfs[base_split]
        all_columns = set(base_df.columns.tolist())
        for metric in metrics:
            if not isinstance(metric, dict):
                continue
            columns = metric.get("columns")
            if columns is not None:
                requested_columns = [columns] if isinstance(columns, str) else list(columns)
                columns = [column for column in requested_columns if column in all_columns]
                for required_column in ("y", "yhat", "w"):
                    if required_column in all_columns and required_column not in columns:
                        columns.append(required_column)
                generation_df = base_df[columns]
            else:
                generation_df = base_df
            provenance = {
                "skill_id": metric.get("skill_id"),
                "hypothesis_id": metric.get("hypothesis_id"),
                "criterion_id": metric.get("criterion_id"),
            }
            requested_skill_id = metric.get("skill_id")
            if requested_skill_id:
                try:
                    skill = self.get_skill(str(requested_skill_id))
                except KeyError as exc:
                    results.append({**metric, "value": None, "error": str(exc)})
                    continue
            else:
                exists_info = self.check_skill_existence(metric)
                if exists_info.get("exists"):
                    name = exists_info.get("matched_id") or metric.get("name") or metric.get("metric")
                    skill = self.get_skill(name)
                    provenance["skill_id"] = skill.name
                else:
                    result = self.generate_new_skill(metric, generation_df)
                    if not isinstance(result, MetricSkill):
                        results.append({**metric, "value": None, "error": result})
                        continue
                    skill = result
                    provenance["skill_id"] = skill.name
            split = metric.get("split")
            if split is not None:
                raw_splits = [split] if isinstance(split, str) else list(split)
                split_indices = [extract_first_number(str(item)) for item in raw_splits]
                split_indices = [idx for idx in split_indices if idx is not None]
                split_names = [f"split_{idx}" for idx in split_indices]
                if not split_names:
                    metric["error"] = f"Invalid split spec: {split}"
                    results.append({**metric, **provenance})
                    continue
            else:
                split_names = ["split_1", "split_2", "split_3"]
            split_names = [s for s in split_names if s in analysis_dfs]
            if not split_names:
                metric["error"] = f"Requested splits not found. Available splits: {available_splits}"
                results.append({**metric, **provenance})
                continue

            universe = metric.get("universe",self.market_pool)
            for split_name in split_names:
                df = analysis_dfs[split_name]
                if columns is not None:
                    existing_columns = [c for c in columns if c in df.columns]
                    df = df[existing_columns]
                date_ranges = metric.get("date_range",None)
                if date_ranges is None:
                    date_ranges = [None]
                elif isinstance(date_ranges, list) and len(date_ranges) == 0:
                    date_ranges = [None]
                elif not isinstance(date_ranges, list):
                    if isinstance(date_ranges, tuple) and len(date_ranges) == 2:
                        date_ranges = [list(date_ranges)]
                    else:
                        date_ranges = [[date_ranges, date_ranges]]
                elif not isinstance(date_ranges[0], (list, tuple)):
                    date_ranges = [date_ranges]
                for date_range in date_ranges:
                    subdf = self._extract_df( df, date_range, universe)
                    if subdf is None or subdf.empty:
                        error = f"No data found for split {split_name} and date range {date_range} and columns {columns} and universe {universe}"
                        subdf = df
                        results.append({
                            **provenance,
                            "name": skill.name,
                            "tags": skill.tags,
                            "description": skill.description,
                            "expression": skill.expression,
                            "whether_default": skill.whether_default,
                            "split": split_name,
                            "date_range": date_range,
                            "columns": columns,
                            "universe": universe,
                            'value': None,
                            'error': error})
                        continue
                    value, error = self.compute_metric(subdf, skill)
                    if (
                        error is None
                        and isinstance(value, dict)
                        and {"feature_importance_mean", "feature_importance_std"}.issubset(value.keys())
                        and float(value.get("feature_importance_mean", 0.0)) == 0.0
                        and float(value.get("feature_importance_std", 0.0)) == 0.0
                    ):
                        fallback_value = self._feature_importance_corr_fallback(subdf, columns)
                        if fallback_value is not None:
                            value = fallback_value
                    results.append({
                            **provenance,
                            "name": skill.name,
                            "tags": skill.tags,
                            "description": skill.description,
                            "expression": skill.expression,
                            "whether_default": skill.whether_default,
                            "split": split_name,
                            "date_range": date_range,
                            "universe": universe,
                            'value': value,
                            'expectation': metric.get("expectation"),
                            'columns': columns,
                            'error': error})
        return results

    def _extract_df(
        self,
        df: pd.DataFrame,
        date_range: Any,
        universe: Any,
    ) -> pd.DataFrame:
        if isinstance(universe, (list, tuple, set)):
            if isinstance(df.index, pd.MultiIndex) and "stock_code" in df.index.names:
                s_idx = df.index.get_level_values("stock_code")
                df = df[s_idx.isin(list[Any](universe))]
            else:
                df = df[df["stock_code"].isin(list[Any](universe))]
        if date_range is None:
            return df
        else:
            start_date_int, end_date_int = int(date_range[0]), int(date_range[1])
            start_date_ts = pd.to_datetime(str(start_date_int), format="%Y%m%d")
            end_date_ts = pd.to_datetime(str(end_date_int), format="%Y%m%d")

            def _build_date_mask(values: Any, index_like: pd.Index) -> pd.Series:
                values_series = values if isinstance(values, pd.Series) else pd.Series(values, index=index_like)
                if pd.api.types.is_datetime64_any_dtype(values_series):
                    date_values = pd.to_datetime(values_series, errors="coerce")
                    return (date_values >= start_date_ts) & (date_values <= end_date_ts)
                numeric_values = pd.to_numeric(values_series, errors="coerce")
                if numeric_values.notna().any():
                    return (numeric_values >= start_date_int) & (numeric_values <= end_date_int)
                date_values = pd.to_datetime(values_series, errors="coerce")
                return (date_values >= start_date_ts) & (date_values <= end_date_ts)

            if isinstance(df.index, pd.MultiIndex) and "date" in df.index.names:
                d_idx = df.index.get_level_values("date")
                df = df[_build_date_mask(d_idx, df.index)]
            else:
                df = df[_build_date_mask(df["date"], df.index)]
        return df

    def _feature_importance_corr_fallback(
        self,
        df: pd.DataFrame,
        selected_columns: Optional[List[str]],
    ) -> Optional[Dict[str, float]]:
        required = {"yhat", "w"}
        if not required.issubset(df.columns):
            return None
        if selected_columns is None:
            candidates = [c for c in df.columns if c not in {"y", "yhat", "w"}]
        else:
            candidates = [c for c in selected_columns if c in df.columns and c not in {"y", "yhat", "w"}]
        if not candidates:
            return None
        yhat = pd.to_numeric(df["yhat"], errors="coerce")
        yhat_std = float(yhat.std(skipna=True)) if len(yhat) else 0.0
        if not np.isfinite(yhat_std) or yhat_std <= 1e-12:
            return None

        corr_vals: List[float] = []
        for feat in candidates:
            tmp = pd.DataFrame(
                {
                    "x": pd.to_numeric(df[feat], errors="coerce"),
                    "yhat": yhat,
                    "w": pd.to_numeric(df["w"], errors="coerce"),
                }
            ).dropna()
            if tmp.empty:
                continue
            w = tmp["w"].to_numpy(dtype=float)
            x = tmp["x"].to_numpy(dtype=float)
            yv = tmp["yhat"].to_numpy(dtype=float)
            corr = weighted_corr(x, yv, w)
            if np.isfinite(corr):
                corr_vals.append(abs(float(corr)))
        if not corr_vals:
            return None
        return {
            "feature_importance_mean": float(np.mean(corr_vals)),
            "feature_importance_std": float(np.std(corr_vals)),
        }


    def compute_metric(self,df: pd.DataFrame, skill: MetricSkill) -> Tuple[Any, Optional[str]]:
        try:
            if df.empty:
                raise ValueError("Metric input has no rows in the requested scope.")
            value = evaluate_metric_expression(
                skill.expression,
                df,
                timeout_seconds=self.metric_eval_timeout_seconds,
            )
            values = list(value.values()) if isinstance(value, dict) else [value]
            if not values or any(
                isinstance(item, (bool, np.bool_))
                or not isinstance(item, Real)
                or not np.isfinite(item)
                for item in values
            ):
                raise ValueError("Metric result must contain finite numeric values; computation is unavailable.")
            error = None
        except Exception as exc:
            value = None
            error = f"{type(exc).__name__}: {exc}"
        return value, error

    def compute_default(self, analysis_dfs: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:


        splits = {
            "split_1": [20150105, 20161231],
            "split_2": [20170105, 20181231],
            "split_3": [20190105, 20221231]
        }

        default_skills = [s for s in self._skills.values() if s.whether_default]
        results: Dict[str, List[Dict[str, Any]]] = {
            "split_1": [],
            "split_2": [],
            "split_3": [],
        }
        results = []
        for split_name,date_range in splits.items():
            subdf = self._extract_df(analysis_dfs[split_name],date_range,universe=None)
            for skill in default_skills:
                value, error = self.compute_metric(
                    skill=skill,
                    df=subdf,
                )
                results.append({
                        "name": skill.name,
                        "tags": skill.tags,
                        "description": skill.description,
                        "expression": skill.expression,
                        "whether_default": skill.whether_default,
                        "split": split_name,
                        "date_range": date_range,
                        "universe": self.market_pool,
                        'value': value,
                        'error': error})
        return results


def _extract_json(payload: str) -> Dict[str, Any]:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        start = payload.find("{")
        end = payload.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(payload[start : end + 1])


SKILL_DEDUPLICATION_PROMPT = """You are deduplicating metric skills.

Query Skill:
- name: {query_name}
- description: {query_description}
- expression: {query_expression}

Candidate Skills (JSON):
{candidates_json}

Decide whether the query skill matches any candidate.
Return JSON only:
{{
  "is_match": true | false,
  "matched_skill_id": "skill_name_or_null",
  "reasoning": "short explanation"
}}
"""

SKILL_GENERATION_USER_MESSAGE = """
Generate a metric skill expression with the following specification.

Metric name:
{query_name}

Metric description:
{query_description}

Metric tag:
{query_tag}

Return the output strictly in the required JSON format.
"""


def _format_skill_text(skill: "MetricSkill") -> str:
    return f"{skill.name}: {skill.description}; {' '.join(skill.tags)}"


def _skill_to_dict(skill: "MetricSkill") -> Dict[str, Any]:
    return {
        "name": skill.name,
        "tags": skill.tags,
        "description": skill.description,
        "expression": skill.expression,
        "whether_default": skill.whether_default,
    }


class SkillVectorDB:
    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []

    def add(self, skill_id: str, data: Dict[str, Any], embedding: List[float]) -> None:
        self.entries.append(
            {"id": skill_id, "data": data, "embedding": embedding}
        )

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.entries:
            return []
        scored = []
        for entry in self.entries:
            score = _cosine_similarity(query_embedding, entry["embedding"])
            scored.append({"id": entry["id"], "data": entry["data"], "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.size == 0 or b_arr.size == 0:
        return 0.0
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def _eval_expression_with_df(
    expression: str,
    df: pd.DataFrame,
    timeout_seconds: float = DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS,
) -> Any:
    return evaluate_metric_expression(expression, df, timeout_seconds=timeout_seconds)
