import ast
import asyncio
import math
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy
import scipy.stats as stats
import sklearn
import sklearn.metrics as metrics
from dash.metrics.expression_eval import (
    DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS,
    evaluate_metric_expression,
)
from dash.metrics.operators import (
    weighted_ic,
    weighted_rank_ic,
    weighted_corr,
    valid_sample_size,
    rank_transform,
    time_mean,
    time_std,
    time_ir,
    time_tstat,
)
from dash.llm.client import get_llm


class MetricDebugger:
    def __init__(
        self,
        llm,
        max_attempts: int = 5,
        timeout_seconds: float = DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS,
    ):
        self.max_attempts = max_attempts
        self.llm = llm
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:

        import re

        pattern = r"```(?:python|py)?\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()

        lines = text.strip().splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()

    def _get_llm(self, user_message: str, system_message: str) -> str:
        try:
            raw = asyncio.run(
                self.llm.generate_with_context(
                    system_message=system_message,
                    messages=[{"role": "user", "content": user_message}],
                )
            )
            return self._strip_markdown_fences(raw)
        except Exception as exc:
            raise RuntimeError(f"Error getting LLM response: {repr(exc)}")

    def _system_message(self) -> str:
        return """
You are a code generator and debugger for quantitative metric functions.
The dataframe contract is strict: write a small scope-local diagnostic and do not
invent columns, split labels, or model artifacts that are not explicitly available.
"""

    def _data_contract(self) -> str:
        return f"""
        Dataframe contract:
        - Available columns are exactly: {self.factor_columns}
        - The dataframe is already sliced to one split, one date range, and one universe.
        - There is no `split`, `train`, `valid`, or regime-label column unless listed above.
        - `w` is a sample weight/mask. Never use it to infer train versus validation rows.
        - The index is usually MultiIndex(date, stock_code). Group by its date level for
          daily cross-sectional statistics.
        - Access only columns listed above. Discover requested feature columns from the
          dataframe instead of hard-coding names that may be absent in another state.
        """

    def _user_message(
        self,
        metric_description: Dict[str, Any],
        code: str,
        stage: str,
        error: Any,
        history: List[Dict[str, Any]]
    ) -> str:
        return f"""

        Task:
        - Generate/fix metric code so it is valid and runnable.
        - Keep implementation consistent with the metric description.
        - Prefer minimal edits when fixing code.

        Constraints:
        - Return ONLY Python code defined as:
          "def compute_metric(df: pd.DataFrame): ... return value"
        {self._data_contract()}
        - The output must be a scalar float or a dictionary of scalar floats.
        - If a metric is undefined (no valid samples, missing required data, or
          a zero denominator), raise ValueError with the reason. Never substitute
          zero for an unavailable result; zero must be a measured value.
        - Do NOT train models inside metric code: no `.fit(...)`, RandomForest,
          or permutation importance. Metrics should be fast diagnostics over
          existing columns such as yhat, y, w, and factor values.
        - Do NOT import any packages. You can only use the packages listed below:
            - numpy as np
            - pandas as pd
            - math
            - scipy
            - sklearn
            - sklearn.metrics as metrics
            - scipy.stats as stats

        Metric Description:
        {metric_description}

        Current Stage:
        {stage}

        Current Error:
        {error}

        Debug History:
        {self._compact_history(history)}

        Current Code:
	        {code}
	        """

    def _generate_initial_code(self, metric_description: Dict[str, Any]) -> str:
        user_message = f"""
Generate metric code from this metric description:
{metric_description}

Constraints:
- Return ONLY Python code defined as:
  "def compute_metric(df: pd.DataFrame): ... return value"
{self._data_contract()}
- The output must be a scalar float or a dictionary of scalar floats.
- If a metric is undefined (no valid samples, missing required data, or
  a zero denominator), raise ValueError with the reason. Never substitute
  zero for an unavailable result; zero must be a measured value.
- Do NOT train models inside metric code: no `.fit(...)`, RandomForest,
  or permutation importance. Metrics should be fast diagnostics over
  existing columns such as yhat, y, w, and factor values.
- Do NOT import any packages. You can only use the packages listed below:
    - numpy as np
    - pandas as pd
    - math
    - scipy
    - sklearn
    - sklearn.metrics as metrics
    - scipy.stats as stats
"""
        return self._get_llm(user_message, self._system_message())

    def _static_check(self, code: str) -> List[str]:
        errors: List[str] = []
        lowered = code.lower()
        if "```" in code:
            errors.append("Code contains markdown fences.")
        for token in ["eval(", "exec(", "open(", "__import__", "subprocess", "requests."]:
            if token in lowered:
                errors.append(f"Forbidden token detected: {token}")
        for token in [".fit(", "randomforest", "permutation_importance"]:
            if token in lowered:
                errors.append(f"Expensive metric pattern is forbidden: {token}")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return errors
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                errors.append("Import statements are forbidden in metric code.")
                break
        return errors

    @staticmethod
    def _compact_history(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        compact: List[Dict[str, Any]] = []
        for item in history[-3:]:
            compact.append(
                {
                    "attempt": item.get("attempt"),
                    "stage": item.get("stage"),
                    "error": MetricDebugger._truncate_text(item.get("error"), 1200),
                }
            )
        return compact

    @staticmethod
    def _truncate_text(value: Any, max_chars: int) -> str:
        text = str(value)
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "...[truncated]"

    def _load_metric_func(self, code: str):
        local_env: Dict[str, Any] = {}
        global_env = {
            "pd": pd,
            "np": np,
            "stats": stats,
            "metrics": metrics,
            "sklearn": sklearn,
            "scipy": scipy,
            "math": math,
            "weighted_ic": weighted_ic,
            "weighted_rank_ic": weighted_rank_ic,
            "weighted_corr": weighted_corr,
            "valid_sample_size": valid_sample_size,
            "rank_transform": rank_transform,
            "time_mean": time_mean,
            "time_std": time_std,
            "time_ir": time_ir,
            "time_tstat": time_tstat,
        }
        src = textwrap.dedent(code).strip()
        exec(src, global_env, local_env)
        func = local_env.get("compute_metric")
        if not callable(func):
            raise ValueError("No callable `compute_metric(df: pd.DataFrame)` found.")
        return func

    def _output_type_check(self, value: Any) -> Optional[str]:





        if isinstance(value, (float, np.floating)):
            return None

        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    return "Dict output key type must be str."
                if not isinstance(v, (float, np.floating)):
                    return "Dict output value type must be float."
            return None

        return "Output type must be float or dict[str, float]."

    def _nan_check(self, value: Any) -> Optional[str]:
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "Float output is NaN or Inf."
            return None

        if isinstance(value, dict):
            if not value:
                return "Dict output is empty."
            vals = np.array(list(value.values()), dtype=float)
            if not np.isfinite(vals).all():
                return "Dict output contains NaN or Inf."
            return None

        return "Output type must be float or dict[str, float]."

    def generate_new_metric(
        self, metric_description: Dict[str, Any], df: pd.DataFrame, factor_columns: List[str]
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        self.factor_columns = factor_columns
        code = self._generate_initial_code(metric_description)
        debug_history: List[Dict[str, Any]] = []
        system_message = self._system_message()

        for attempt in range(1, self.max_attempts + 1):

            static_errors = self._static_check(code)
            if static_errors:
                error = {"type": "StaticPolicyError", "message": static_errors}
                debug_history.append(
                    {"attempt": attempt, "stage": "static", "error": error, "code": code}
                )
                if attempt >= self.max_attempts:
                    break
                user_message = self._user_message(metric_description, code, "Static Check", static_errors, debug_history)
                code = self._get_llm(
                    user_message,
                    system_message
                )
                continue


            try:
                ast.parse(code)
            except SyntaxError as exc:
                error = {"type": "SyntaxError", "message": f"{exc.msg} at line {exc.lineno}"}
                debug_history.append(
                    {"attempt": attempt, "stage": "syntax", "error": error, "code": code}
                )
                if attempt >= self.max_attempts:
                    break
                user_message = self._user_message(metric_description, code, "Syntax Check", error, debug_history)
                code = self._get_llm(
                    user_message,
                    system_message,
                )
                continue


            try:
                self._load_metric_func(code)
            except Exception as exc:
                error = repr(exc)
                debug_history.append(
                    {"attempt": attempt, "stage": "load", "error": error, "code": code}
                )
                if attempt >= self.max_attempts:
                    break
                user_message = self._user_message(metric_description, code, "Load Function", error, debug_history)
                code = self._get_llm(
                    user_message,
                    system_message,
                )
                continue


            try:
                value = evaluate_metric_expression(
                    code,
                    df,
                    timeout_seconds=self.timeout_seconds,
                )
            except Exception as exc:
                error = repr(exc)
                debug_history.append(
                    {"attempt": attempt, "stage": "run", "error": error, "code": code}
                )
                if attempt >= self.max_attempts:
                    break
                user_message = self._user_message(metric_description, code, "Dynamic Run", error, debug_history)
                code = self._get_llm(
                    user_message,
                    system_message,
                )
                continue


            type_error = self._output_type_check(value)
            if type_error is not None:
                debug_history.append(
                    {"attempt": attempt, "stage": "type", "error": type_error, "code": code}
                )
                if attempt >= self.max_attempts:
                    break
                user_message = self._user_message(metric_description, code, "Output Type Check", type_error, debug_history)
                code = self._get_llm(
                    user_message,
                    system_message,
                )
                continue


            nan_error = self._nan_check(value)
            if nan_error is not None:
                debug_history.append(
                    {"attempt": attempt, "stage": "nan", "error": nan_error, "code": code}
                )
                if attempt >= self.max_attempts:
                    break
                user_message = self._user_message(metric_description, code, "NaN Check", nan_error, debug_history)
                code = self._get_llm(
                    user_message,
                    system_message,
                )
                continue

            return {
                "code": code,
                "value": value,
                "debug_history": debug_history,
            }

        last_error = debug_history[-1]["error"] if debug_history else "Unknown error"
        return {"code": code, "value": None, "error": last_error}
