
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from qagent.execution.factor_validation import (
    collect_factor_source_errors,
    factor_source_hash,
    load_restricted_factor_function,
    run_factor_with_timeout,
    validate_factor_output,
    validate_point_in_time,
)
from qagent.llm.client import OpenAILLM, get_llm


class FeatureView:
    __slots__ = ("X", "idx")

    def __init__(self, X: np.ndarray, idx: dict):
        self.X = X
        self.idx = idx

    def __getattr__(self, name):
        return self.X[..., self.idx[name]]


_REPAIR_SYSTEM_MESSAGE = """
You repair generated quantitative factor functions.

Return only the complete corrected Python source for exactly one function:
`def compute(df: pd.DataFrame) -> pd.Series: ...`

Hard constraints:
- Use only the supplied `(date, stock_code)` DataFrame and its columns.
- Do not import modules, read files, access labels/weights, or execute dynamic code.
- Every stock time-series operation must be isolated with
  `groupby(level="stock_code")` or `groupby(level=1)`.
- Use only current and past rows: no negative periods, centered windows,
  backward filling, interpolation, descending-time calculations, or full-history fits.
- Current-date cross-sectional operations must group by date.
- Preserve the exact input index without assigning a different object to `.index`.
- Return one numeric pandas Series and keep NaN coverage reasonable.
- Do not include markdown fences, explanations, or comments outside the function.
"""


_REPAIR_USER_TEMPLATE = """
Intended factor mechanism:
{idea}

Current source:
{code}

Validation failure:
{error}

Previous failure summary:
{history}

Correct the root cause while preserving the intended mechanism.
"""


class Debugger_DF:
    def __init__(
        self,
        config,
        max_attempts: int = 2,
        timeout_seconds: float = 300,
        llm: Optional[OpenAILLM] = None,
        validation_frames: Optional[Sequence[pd.DataFrame]] = None,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.llm = llm if llm is not None else get_llm(config)
        self.max_attempts = int(max_attempts)
        self.timeout_seconds = float(timeout_seconds)
        self.validation_frames = tuple(validation_frames or ())
        self.last_validation_report: Dict[str, Any] = {}

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        stripped = (text or "").strip()
        match = re.match(
            r"^```(?:python|py)?\s*\n?(.*?)```\s*$",
            stripped,
            flags=re.DOTALL,
        )
        return match.group(1).strip() if match else stripped

    def _get_llm(self, user_message: str, system_message: str) -> str:
        try:
            response = asyncio.run(
                self.llm.generate_with_context(
                    system_message=system_message,
                    messages=[{"role": "user", "content": user_message}],
                    component="review.factor_debugger",
                )
            )
        except Exception as exc:
            raise RuntimeError(f"Error getting factor repair response: {exc!r}") from exc
        return self._strip_markdown_fences(response)

    def _validation_input(
        self,
        fallback: pd.DataFrame,
    ) -> Union[pd.DataFrame, Sequence[pd.DataFrame]]:
        return self.validation_frames if self.validation_frames else fallback

    def debug(self, factor_dic: dict, df: pd.DataFrame) -> Tuple[Optional[str], Optional[pd.Series]]:
        code = str(factor_dic.get("func") or "")
        idea = str(factor_dic.get("idea") or "")
        history: List[Dict[str, Any]] = []
        last_error = "factor validation did not run"

        for attempt in range(1, self.max_attempts + 1):
            try:
                static_errors = self._static_check_information_leakage(code)
                if static_errors:
                    raise ValueError("; ".join(static_errors))
                factor_func = self._load_factor_func(code)
                report = self._check_information_leakage(
                    factor_func,
                    frames=self._validation_input(df),
                )
                factor = self._run_factor_func(factor_func, df)
                report = dict(report)
                report["source_hash"] = factor_source_hash(code)
                self.last_validation_report = report
                factor_dic["func"] = code
                factor_dic["validation"] = report
                return None, factor
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                history.append({"attempt": attempt, "error": last_error})
                if attempt >= self.max_attempts:
                    break
                user_message = _REPAIR_USER_TEMPLATE.format(
                    idea=idea,
                    code=code,
                    error=last_error,
                    history=json.dumps(history[-1:], ensure_ascii=False, default=str),
                )
                code = self._get_llm(user_message, _REPAIR_SYSTEM_MESSAGE)

        factor_dic["func"] = code
        self.last_validation_report = {}
        return f"Factor validation failed after {self.max_attempts} attempts: {last_error}", None

    def _load_factor_func(self, func_code: str):
        return load_restricted_factor_function(func_code, function_name="compute")

    def _run_with_timeout(self, func, *args):
        if len(args) != 1 or not isinstance(args[0], pd.DataFrame):
            raise TypeError("Factor execution expects exactly one pandas DataFrame argument")
        return run_factor_with_timeout(func, args[0], self.timeout_seconds)

    def _run_factor_func(self, factor_func, df: pd.DataFrame) -> pd.Series:
        factor = run_factor_with_timeout(factor_func, df, self.timeout_seconds)
        validate_factor_output(
            df,
            factor,
            expected_output="series",
            max_nan_fraction=0.7,
        )
        return factor

    def _check_information_leakage(
        self,
        factor_func,
        frames: Optional[Union[pd.DataFrame, Sequence[pd.DataFrame]]] = None,
    ) -> Dict[str, Any]:
        validation_frames = frames if frames is not None else self.validation_frames
        if isinstance(validation_frames, Sequence) and not isinstance(
            validation_frames, pd.DataFrame
        ):
            if not validation_frames:
                raise ValueError("No factor validation data is available")
        elif validation_frames is None:
            raise ValueError("No factor validation data is available")
        return validate_point_in_time(
            factor_func,
            validation_frames,
            expected_output="series",
            timeout_seconds=self.timeout_seconds,
            max_nan_fraction=0.7,
        )

    def _static_check_information_leakage(self, func_code: str) -> List[str]:
        return collect_factor_source_errors(func_code, allow_imports=False)


__all__ = ["Debugger_DF", "FeatureView"]
