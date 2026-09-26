from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from qagent.data.loading import (
    attach_index_features,
    get_split_date_dict,
    load_index_df,
    load_prediction_splits,
)
from qagent.llm.client import OpenAILLM
from qagent.llm.state.models import Hypothesis, Observation, ReasoningStep, RequestedMetricSpec, Solution
from qagent.metrics.metric_schema import MetricSchema, compute_delta, round_metric_schema


@dataclass
class SearchStateBase:


    state_id: str
    save_path: str
    prediction_path: str = field(init=False)
    code_path: str
    config_path: str
    active_factors: List[Dict[str, Any]] = field(default_factory=list)
    prediction_df: Optional[Dict[str, pd.DataFrame]] = None
    input_df: Optional[pd.DataFrame] = None
    parent_state_id: Optional[str] = None
    parent_solution_id: Optional[str] = None
    reasoning_steps: List[ReasoningStep] = field(default_factory=list)
    generated_observation_ids: List[str] = field(default_factory=list)
    status: str = "active"
    score: Optional[float] = None
    analysis_data: Optional[Dict[str, pd.DataFrame]] = None
    requested_metrics: Optional[List[RequestedMetricSpec]] = None
    whether_execute_success: bool = True
    metric_schema: Optional[Dict[str, Any]] = None
    inference_score: Optional[Dict[str, Any]] = None
    execution_error: Optional[str] = None
    llm: Optional[OpenAILLM] = None
    protocol_config: Dict[str, Any] = field(default_factory=dict)
    metric_schema_config: Dict[str, Any] = field(default_factory=dict)
    split_date_dict: Dict[str, Any] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.prediction_path = os.path.join(self.save_path, "fit")
        if self.protocol_config:
            self.split_date_dict = get_split_date_dict(self.protocol_config)

    @staticmethod
    def _to_jsonable(value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, dict):
            return {str(k): SearchStateBase._to_jsonable(v) for k, v in value.items()}
        if isinstance(value, list):
            return [SearchStateBase._to_jsonable(v) for v in value]
        if isinstance(value, tuple):
            return [SearchStateBase._to_jsonable(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        return value

    def _write_json_file(self, target_dir: str, filename: str, payload: Any) -> str:
        os.makedirs(target_dir, exist_ok=True)
        file_path = os.path.join(target_dir, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(
                self._to_jsonable(payload),
                f,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        return file_path

    def _create_artifact_snapshot_dir(self) -> str:
        artifacts_root = os.path.join(self.save_path, "artifacts")
        os.makedirs(artifacts_root, exist_ok=True)
        existing_indices = []
        for entry in os.listdir(artifacts_root):
            if not entry.startswith("save_"):
                continue
            suffix = entry.replace("save_", "", 1)
            if suffix.isdigit():
                existing_indices.append(int(suffix))
        next_index = max(existing_indices, default=0) + 1
        snapshot_dir = os.path.join(artifacts_root, f"save_{next_index:03d}")
        os.makedirs(snapshot_dir, exist_ok=True)
        return snapshot_dir

    def save_state_artifacts(self) -> Dict[str, str]:
        snapshot_dir = self._create_artifact_snapshot_dir()
        state_info = {
            "state_id": self.state_id,
            "code_path": self.code_path,
            "config_path": self.config_path,
            "parent_state_id": self.parent_state_id,
            "parent_solution_id": self.parent_solution_id,
            "reasoning_steps": self.reasoning_steps,
            "generated_observation_ids": self.generated_observation_ids,
            "status": self.status,
            "score": self.score,
            "inference_score": self.inference_score,
            "whether_execute_success": self.whether_execute_success,
            "execution_error": self.execution_error,
            "protocol_config": self.protocol_config,
        }
        requested_metrics = self.requested_metrics or []
        active_factors = self.active_factors or []
        metric_schema: Dict[str, Any] = {}
        if self.metric_schema is not None:
            metric_schema = self.metric_schema
        elif self.whether_execute_success:
            metric_schema = self.get_metric_schema()

        artifacts = {
            "artifact_dir": snapshot_dir,
            "state_info": self._write_json_file(snapshot_dir, "state_info.json", state_info),
            "metric_schema": self._write_json_file(snapshot_dir, "metric_schema.json", metric_schema),
            "requested_metrics": self._write_json_file(snapshot_dir, "requested_metrics.json", requested_metrics),
            "active_factors": self._write_json_file(snapshot_dir, "active_factors.json", active_factors),
        }
        if self.execution_error:
            artifacts["execution_error"] = self._write_json_file(
                snapshot_dir,
                "execution_error.json",
                {"error": self.execution_error},
            )
        return artifacts

    def save_reasoning_artifacts(
        self,
        observation: Observation,
        hypothesis: Hypothesis,
        solution: Solution,
    ) -> Dict[str, str]:
        reasoning_dir = os.path.join(self.save_path, "reasoning_artifacts")
        observation_info = {
            "observation_id": observation.observation_id,
            "state_id": observation.state_id,
            "description": observation.description,
            "status": observation.status,
            "hypothesis_ids": observation.hypothesis_ids,
            "metadata": observation.metadata,
        }
        hypothesis_info = {
            "hypothesis_id": hypothesis.hypothesis_id,
            "observation_id": hypothesis.observation_id,
            "claim": hypothesis.claim,
            "mechanism": hypothesis.mechanism,
            "hypothesis_type": hypothesis.hypothesis_type,
            "factual_premises": hypothesis.factual_premises,
            "diagnostic_criteria": hypothesis.diagnostic_criteria,
            "factual_premise_results": hypothesis.factual_premise_results,
            "evidence_plan": hypothesis.evidence_plan,
            "evidence_bundle": hypothesis.evidence_bundle,
            "verdict_details": hypothesis.verdict_details,
            "support_status": hypothesis.support_status,
            "utility_status": hypothesis.utility_status,
            "status": hypothesis.status,
            "reasoning": hypothesis.reasoning,
            "solution_ids": hypothesis.solution_ids,
            "remaining_solution_ids": hypothesis.remaining_solution_ids,
            "requested_metrics": hypothesis.requested_metrics,
        }
        solution_info = {
            "solution_id": solution.solution_id,
            "hypothesis_id": solution.hypothesis_id,
            "solution_type": solution.solution_type,
            "change_scope": solution.change_scope,
            "description": solution.description,
            "mechanism": solution.mechanism,
            "scope_rationale": solution.scope_rationale,
            "change_set": solution.change_set,
            "factor_intervention": solution.factor_intervention,
            "model_intervention": solution.model_intervention,
            "target_components": solution.target_components,
            "expected_metric_effects": solution.expected_metric_effects,
            "implementation_notes": solution.implementation_notes,
            "success_criteria": solution.success_criteria,
            "validation_checks": solution.validation_checks,
            "promise_score": solution.promise_score,
            "rank_score": solution.rank_score,
            "judge_verdict": solution.judge_verdict,
            "judge_reasoning": solution.judge_reasoning,
            "judge_score": solution.judge_score,
            "eval_result": solution.eval_result,
            "status": solution.status,
            "resulting_state_id": solution.resulting_state_id,
            "score": solution.score,
            "state_id": solution.state_id,
            "whether_execute_success": solution.whether_execute_success,
        }

        return {
            "observation": self._write_json_file(
                reasoning_dir,
                f"observation_{observation.observation_id}.json",
                observation_info,
            ),
            "hypothesis": self._write_json_file(
                reasoning_dir,
                f"hypothesis_{hypothesis.hypothesis_id}.json",
                hypothesis_info,
            ),
            "solution": self._write_json_file(
                reasoning_dir,
                f"solution_{solution.solution_id}.json",
                solution_info,
            ),
        }

    def __getattribute__(self, name: str):
        if name == "prediction_df":
            data = object.__getattribute__(self, "__dict__").get("prediction_df", None)
            if data is None:
                prediction_path = object.__getattribute__(self, "prediction_path")
                if not os.path.isdir(prediction_path) or not any(os.scandir(prediction_path)):
                    return None
                object.__getattribute__(self, "get_prediction_sequence")()
                data = object.__getattribute__(self, "__dict__").get("prediction_df", None)
            return data
        if name == "input_df":
            data = object.__getattribute__(self, "__dict__").get("input_df", None)
            if data is None:
                object.__getattribute__(self, "get_input_data")()
                data = object.__getattribute__(self, "__dict__").get("input_df", None)
            return data
        return object.__getattribute__(self, name)

    def get_input_data(self) -> pd.DataFrame:
        raise NotImplementedError

    def execute_running(self) -> Dict[str, Any]:
        raise NotImplementedError

    def get_prediction_sequence(self) -> Dict[str, pd.DataFrame]:
        self.prediction_df = load_prediction_splits(self.prediction_path, self.split_date_dict)
        return self.prediction_df

    def get_analysis_data(self) -> Dict[str, pd.DataFrame]:
        if self.analysis_data is not None:
            return self.analysis_data
        cached_prediction_df = object.__getattribute__(self, "__dict__").get("prediction_df", None)
        if cached_prediction_df is None:
            cached_prediction_df = self.get_prediction_sequence()
            self.prediction_df = cached_prediction_df
        cached_input_df = object.__getattribute__(self, "__dict__").get("input_df", None)
        if cached_input_df is None:
            cached_input_df = self.get_input_data()
            self.input_df = cached_input_df

        input_df_aligned = self.input_df.copy()
        if isinstance(input_df_aligned.index, pd.MultiIndex) and input_df_aligned.index.nlevels >= 2:
            date_idx = input_df_aligned.index.get_level_values(0)
            stock_idx = input_df_aligned.index.get_level_values(1)
            if np.issubdtype(date_idx.dtype, np.integer):
                date_int = date_idx.astype(int)
            else:
                date_int = pd.to_datetime(date_idx, errors="coerce").strftime("%Y%m%d").astype(int)
            input_df_aligned.index = pd.MultiIndex.from_arrays(
                [date_int, stock_idx],
                names=["date", "stock_code"],
            )
        elif isinstance(input_df_aligned.index, pd.DatetimeIndex):
            input_df_aligned.index = input_df_aligned.index.strftime("%Y%m%d").astype(int)
            input_df_aligned.index.name = "date"
        self.input_df = input_df_aligned

        analysis_dfs = {}
        for split_name, prediction_df in (self.prediction_df or {}).items():
            analysis_dfs[split_name] = self.input_df.join(prediction_df, how="right")
        self.analysis_data = analysis_dfs
        return analysis_dfs

    def get_metric_schema(self) -> Dict[str, Any]:
        if self.metric_schema is not None:
            return self.metric_schema
        metric_schema_path = os.path.join(self.save_path, "metric_schema.json")
        if os.path.exists(metric_schema_path):
            with open(metric_schema_path, "r", encoding="utf-8") as f:
                loaded_metric_schema = json.load(f)
            if isinstance(loaded_metric_schema, dict):
                self.metric_schema = round_metric_schema(loaded_metric_schema)
                return self.metric_schema

        index_df = load_index_df(self.protocol_config.get("dataset").get("index_path"))
        prediction_splits = self.get_prediction_sequence()
        prediction_splits = attach_index_features(prediction_splits, index_df)
        metric_schema = MetricSchema(
            date_range=self.split_date_dict,
            data_dict=prediction_splits,
            **self.metric_schema_config,
        )
        self.metric_schema = metric_schema.compute()
        return self.metric_schema

    def get_metric_schema_delta(
        self,
        baseline_metric_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        new_metric_schema = self.get_metric_schema()

        if baseline_metric_schema is None:
            parent_state = getattr(self, "parent_state", None)
            if parent_state is not None and hasattr(parent_state, "get_metric_schema"):
                baseline_metric_schema = parent_state.get_metric_schema()
            else:
                raise ValueError(
                    "baseline_metric_schema is required when parent_state is not attached."
                )

        return compute_delta(baseline_metric_schema, new_metric_schema)
