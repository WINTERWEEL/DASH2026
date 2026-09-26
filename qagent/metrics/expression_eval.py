from __future__ import annotations

import math
import multiprocessing as mp
import queue
import textwrap
import traceback
from typing import Any, Dict

import numpy as np
import pandas as pd
import scipy
import scipy.stats as stats
import sklearn
import sklearn.metrics as metrics
import sklearn.preprocessing

from qagent.metrics.operators import (
    rank_transform,
    time_ir,
    time_mean,
    time_std,
    time_tstat,
    valid_sample_size,
    weighted_corr,
    weighted_ic,
    weighted_rank_ic,
)

DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS = 60.0


def evaluate_metric_expression(
    expression: str,
    df: pd.DataFrame,
    timeout_seconds: float = DEFAULT_METRIC_EVAL_TIMEOUT_SECONDS,
) -> Any:

    source = textwrap.dedent(expression).strip()
    if timeout_seconds is None or timeout_seconds <= 0:
        return _eval_expression_inline(source, df)
    return _eval_expression_in_process(source, df, float(timeout_seconds))


def _eval_expression_in_process(
    expression: str,
    df: pd.DataFrame,
    timeout_seconds: float,
) -> Any:
    ctx = _multiprocessing_context()
    result_queue = ctx.Queue(maxsize=1)
    process = ctx.Process(
        target=_metric_eval_worker,
        args=(expression, df, result_queue),
    )
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(2.0)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(2.0)
        raise TimeoutError(
            f"Metric function exceeded time limit of {timeout_seconds:g}s"
        )

    try:
        payload = result_queue.get_nowait()
    except queue.Empty:
        raise RuntimeError(
            f"Metric worker exited without a result. exitcode={process.exitcode}"
        )

    if payload.get("ok"):
        return payload.get("value")
    raise RuntimeError(payload.get("error", "Metric worker failed."))


def _multiprocessing_context() -> mp.context.BaseContext:
    if "fork" in mp.get_all_start_methods():
        return mp.get_context("fork")
    return mp.get_context()


def _metric_eval_worker(
    expression: str,
    df: pd.DataFrame,
    result_queue: Any,
) -> None:
    try:
        value = _eval_expression_inline(expression, df)
        result_queue.put({"ok": True, "value": _to_jsonable(value)})
    except BaseException as exc:
        result_queue.put(
            {
                "ok": False,
                "error": (
                    f"{type(exc).__name__}: {exc}\n"
                    f"{traceback.format_exc(limit=5)}"
                ),
            }
        )


def _eval_expression_inline(expression: str, df: pd.DataFrame) -> Any:
    safe_env: Dict[str, Any] = _metric_globals()
    exec(expression, safe_env)
    compute_fn = safe_env.get("compute_metric")
    if not callable(compute_fn):
        raise ValueError("expression must define a callable named 'compute_metric(df)'.")
    return compute_fn(df)


def _metric_globals() -> Dict[str, Any]:
    return {
        "__builtins__": __builtins__,
        "np": np,
        "pd": pd,
        "math": math,
        "scipy": scipy,
        "stats": stats,
        "sklearn": sklearn,
        "metrics": metrics,
        "sklearn.metrics": metrics,
        "sklearn.preprocessing": sklearn.preprocessing,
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


def _to_jsonable(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, pd.Series):
        if len(x) == 1:
            return _to_jsonable(x.iloc[0])
        return {str(k): _to_jsonable(v) for k, v in x.to_dict().items()}
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient="list")
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    return x
