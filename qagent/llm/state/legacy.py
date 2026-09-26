from __future__ import annotations

import json
import os
import traceback
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from qagent.data.loading import compute_inference_score_from_test_predictions
from qagent.execution.sandbox import run_in_sandbox
from qagent.llm.factors.base import FactorsBase
from qagent.llm.state.base import SearchStateBase


@dataclass
class FactorSearchState(SearchStateBase):


    factor_base: Optional[FactorsBase] = None

    def get_input_data(self) -> pd.DataFrame:
        cached_input_df = object.__getattribute__(self, "__dict__").get("input_df", None)
        if cached_input_df is not None:
            return cached_input_df
        if self.factor_base is None:
            raise ValueError("FactorSearchState requires factor_base.")

        train_df, inference_df = self.factor_base.get_input_data(self.active_factors)
        self.input_df = pd.concat([train_df, inference_df], axis=0)
        return self.input_df

    def execute_running(self) -> Optional[Dict[str, Any]]:
        df = self.get_input_data()
        self.prediction_path = os.path.join(self.save_path, "fit")
        aggregated_result_path = os.path.join(self.save_path, "aggregated_result.json")
        has_existing_fit = os.path.isdir(self.prediction_path) and any(os.scandir(self.prediction_path))
        if has_existing_fit:
            if os.path.exists(aggregated_result_path):
                with open(aggregated_result_path, "r", encoding="utf-8") as f:
                    json.load(f)
        else:
            try:
                run_in_sandbox(df, self.save_path, self.code_path, self.protocol_config)
            except Exception as exc:
                error_log_path = os.path.join(self.save_path, "execute_error.log")
                os.makedirs(self.save_path, exist_ok=True)
                with open(error_log_path, "w", encoding="utf-8") as f:
                    f.write(f"{type(exc).__name__}: {exc}\n")
                    f.write(traceback.format_exc())
                self.inference_score = None
                return None

        has_fit_csv = False
        if os.path.isdir(self.prediction_path):
            for _, _, files in os.walk(self.prediction_path):
                if any(name.endswith(".csv") for name in files):
                    has_fit_csv = True
                    break
        if not has_fit_csv:
            error_log_path = os.path.join(self.save_path, "execute_error.log")
            os.makedirs(self.save_path, exist_ok=True)
            with open(error_log_path, "w", encoding="utf-8") as f:
                f.write("RuntimeError: No CSV outputs were generated under fit/.\n")
            self.inference_score = None
            return None

        try:
            self.get_metric_schema()
            parent_state = getattr(self, "parent_state", None)
            if parent_state is not None and hasattr(parent_state, "get_metric_schema"):
                delta = self.get_metric_schema_delta()
                summary = delta.get("summary_scores_across_splits_for_validset") or {}
                self.score = summary.get("summary_score")
            else:
                self.score = 0.0
        except Exception as exc:
            error_log_path = os.path.join(self.save_path, "execute_error.log")
            os.makedirs(self.save_path, exist_ok=True)
            with open(error_log_path, "a", encoding="utf-8") as f:
                f.write(f"{type(exc).__name__}: {exc}\n")
                f.write(traceback.format_exc())
                f.write("\n")
            self.metric_schema = None
            self.inference_score = None
            self.score = None
            return None



        try:
            dataset_cfg = self.protocol_config.get("dataset") or {}
            evaluate_range = dataset_cfg.get("evaluate_range") or []
            self.inference_score = compute_inference_score_from_test_predictions(
                self.prediction_path,
                evaluate_range[0],
                evaluate_range[1],
            )
        except Exception as exc:
            self.inference_score = None
            ood_error_path = os.path.join(self.save_path, "ood_evaluation_error.log")
            with open(ood_error_path, "a", encoding="utf-8") as f:
                f.write(f"{type(exc).__name__}: {exc}\n")
                f.write(traceback.format_exc())
                f.write("\n")
        return {"search_status": "passed"}
