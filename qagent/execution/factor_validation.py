
from __future__ import annotations

import ast
import hashlib
import math
import multiprocessing as mp
import textwrap
import traceback
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy
import scipy.stats as stats


VALIDATOR_VERSION = "factor-pit-v3"
DEFAULT_MAX_DATES = 512
DEFAULT_MAX_STOCKS = 12
DEFAULT_TOLERANCE = 1e-7


class FactorValidationError(ValueError):
    pass


def factor_source_hash(source: str) -> str:
    normalized = textwrap.dedent(source or "").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _qualified_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _qualified_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _literal_value(node: Optional[ast.AST], constants: Dict[str, Any]) -> Any:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal_value(node.operand, constants)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _call_argument(
    node: ast.Call,
    position: int,
    keyword_names: Iterable[str],
) -> Optional[ast.AST]:
    if len(node.args) > position:
        return node.args[position]
    names = set(keyword_names)
    for keyword in node.keywords:
        if keyword.arg in names:
            return keyword.value
    return None


def _groupby_level(node: ast.AST, constants: Dict[str, Any]) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "groupby":
        return None
    level_node = next(
        (keyword.value for keyword in node.keywords if keyword.arg == "level"),
        None,
    )
    level = _literal_value(level_node, constants)
    if level is None:
        by_node = _call_argument(node, 0, ("by",))
        level = _literal_value(by_node, constants)
    if level in (1, "stock_code"):
        return "stock"
    if level in (0, "date"):
        return "date"
    return "unknown"


class _FactorAstValidator(ast.NodeVisitor):
    _FORBIDDEN_BUILTINS = {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
    _FORBIDDEN_IO_ATTRIBUTES = {
        "load",
        "loads",
        "read_clipboard",
        "read_csv",
        "read_excel",
        "read_feather",
        "read_fwf",
        "read_gbq",
        "read_hdf",
        "read_html",
        "read_json",
        "read_orc",
        "read_parquet",
        "read_pickle",
        "read_sas",
        "read_spss",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_stata",
        "read_table",
        "read_xml",
        "save",
        "savetxt",
        "to_clipboard",
        "to_csv",
        "to_excel",
        "to_feather",
        "to_hdf",
        "to_json",
        "to_orc",
        "to_parquet",
        "to_pickle",
        "to_sql",
    }
    _FIT_METHODS = {"fit", "fit_predict", "fit_transform", "partial_fit"}
    _BACKWARD_FILL_METHODS = {"backfill", "bfill"}
    _TIME_METHODS = {
        "cummax",
        "cummin",
        "cumprod",
        "cumsum",
        "diff",
        "ewm",
        "expanding",
        "pct_change",
        "rolling",
        "shift",
    }
    _FULL_SAMPLE_AGGREGATES = {
        "max",
        "mean",
        "median",
        "min",
        "quantile",
        "rank",
        "std",
        "sum",
        "var",
    }
    _ALLOWED_IMPORT_ROOTS = {"__future__", "math", "numpy", "pandas", "scipy"}

    def __init__(self, *, allow_imports: bool) -> None:
        self.allow_imports = allow_imports
        self.errors: List[str] = []
        self.constants: Dict[str, Any] = {}
        self.provenance: Dict[str, str] = {}
        self.frame_names = {"df", "x_frame"}

    def _error(self, node: ast.AST, message: str) -> None:
        line = getattr(node, "lineno", None)
        rendered = f"line {line}: {message}" if line is not None else message
        if rendered not in self.errors:
            self.errors.append(rendered)

    def _provenance(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            if node.id in self.frame_names:
                return "panel"
            return self.provenance.get(node.id, "unknown")
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return self._provenance(node.value)
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.Compare)):
            children = list(ast.iter_child_nodes(node))
            child_values = {self._provenance(child) for child in children}
            if "panel" in child_values or "panel_series" in child_values:
                return "panel_series"
            return "unknown"
        if isinstance(node, ast.UnaryOp):
            return self._provenance(node.operand)
        if not isinstance(node, ast.Call):
            return "unknown"

        group_level = _groupby_level(node, self.constants)
        if group_level == "stock":
            return "grouped_stock"
        if group_level == "date":
            return "grouped_date"
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            receiver = self._provenance(node.func.value)
            if method in {"ewm", "expanding", "rolling"} and receiver in {
                "grouped_stock",
                "panel_series",
            }:
                return "windowed"
            if receiver == "windowed":
                return "panel_series"
            if receiver == "grouped_date" and method in {
                "first",
                "last",
                "max",
                "mean",
                "median",
                "min",
                "sum",
            }:
                return "date_series"
            if receiver in {"grouped_stock", "panel", "panel_series"}:
                return "panel_series"
            if receiver == "date_series":
                return "date_series"
        return "unknown"

    @staticmethod
    def _assigned_names(target: ast.AST) -> List[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            names: List[str] = []
            for item in target.elts:
                names.extend(_FactorAstValidator._assigned_names(item))
            return names
        return []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for argument in list(node.args.args) + list(node.args.kwonlyargs):
            if argument.arg in {"df", "x_frame"}:
                self.frame_names.add(argument.arg)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._error(node, "async functions are not allowed in factor code")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._error(node, "class definitions are not allowed in factor code")

    def visit_Import(self, node: ast.Import) -> None:
        roots = {alias.name.split(".", 1)[0] for alias in node.names}
        if not self.allow_imports or not roots.issubset(self._ALLOWED_IMPORT_ROOTS):
            self._error(node, "imports are not allowed in generated factor functions")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".", 1)[0]
        if not self.allow_imports or root not in self._ALLOWED_IMPORT_ROOTS:
            self._error(node, "imports are not allowed in generated factor functions")

    def visit_Assign(self, node: ast.Assign) -> None:
        value = _literal_value(node.value, self.constants)
        source_provenance = self._provenance(node.value)
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr == "index":
                self._error(target, "direct index assignment is forbidden")
            for name in self._assigned_names(target):
                if value is not None:
                    self.constants[name] = value
                if source_provenance != "unknown":
                    self.provenance[name] = source_provenance
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Attribute) and node.target.attr == "index":
            self._error(node.target, "direct index assignment is forbidden")
        if node.value is not None:
            value = _literal_value(node.value, self.constants)
            source_provenance = self._provenance(node.value)
            for name in self._assigned_names(node.target):
                if value is not None:
                    self.constants[name] = value
                if source_provenance != "unknown":
                    self.provenance[name] = source_provenance
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._FORBIDDEN_BUILTINS:
            self._error(node, f"forbidden builtin `{node.id}`")
        if node.id.startswith("__"):
            self._error(node, "dunder access is forbidden")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__"):
            self._error(node, "dunder attribute access is forbidden")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, str):
            return
        lowered = node.value.lower()
        if any(
            marker in lowered
            for marker in (
                "beta_adjusted_return",
                "label_path",
                "target_path",
                "w_path",
                "y_path",
            )
        ):
            self._error(node, "target, label, or weight paths are forbidden")
        if ("/" in lowered or "\\" in lowered) and lowered.endswith(
            (".csv", ".feather", ".h5", ".json", ".npy", ".npz", ".parquet", ".pkl")
        ):
            self._error(node, "external data paths are forbidden")

    def _validate_period(self, node: ast.Call, method: str) -> None:
        argument = _call_argument(node, 0, ("periods",))
        if argument is None:
            return
        value = _literal_value(argument, self.constants)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            self._error(node, f"`{method}` periods must be a statically verifiable number")
        elif value < 0:
            self._error(node, f"forward-looking `{method}` with periods={value} is forbidden")

    def _validate_window(self, node: ast.Call, method: str) -> None:
        if method == "rolling":
            window_node = _call_argument(node, 0, ("window",))
            window = _literal_value(window_node, self.constants)
            if not isinstance(window, (int, float)) or isinstance(window, bool) or window <= 0:
                self._error(node, "rolling window must be a statically verifiable positive number")
            center_node = _call_argument(node, 2, ("center",))
            center = _literal_value(center_node, self.constants)
            if center is True:
                self._error(node, "centered rolling windows use future observations")

    def _validate_grouping(self, node: ast.Call, method: str) -> None:
        if not isinstance(node.func, ast.Attribute):
            return
        receiver = node.func.value
        immediate_group = _groupby_level(receiver, self.constants)
        receiver_provenance = self._provenance(receiver)
        if immediate_group == "date":
            self._error(
                node,
                f"`{method}` is applied within each date; time-series operations must group by stock",
            )
        elif receiver_provenance in {"panel", "panel_series", "grouped_date"}:
            self._error(
                node,
                f"`{method}` is applied to panel data without per-stock isolation",
            )

    def visit_Call(self, node: ast.Call) -> None:
        qualified = _qualified_name(node.func)
        method = node.func.attr if isinstance(node.func, ast.Attribute) else qualified

        if qualified in self._FORBIDDEN_BUILTINS:
            self._error(node, f"forbidden call `{qualified}`")
        if method in self._FORBIDDEN_IO_ATTRIBUTES:
            self._error(node, f"file or external-data operation `{method}` is forbidden")
        if method in self._FIT_METHODS:
            self._error(node, f"full-sample estimator operation `{method}` is forbidden")
        if method in self._BACKWARD_FILL_METHODS:
            self._error(node, f"future-dependent fill `{method}` is forbidden")
        if method == "interpolate":
            self._error(node, "interpolation is forbidden because it can consume future values")
        if method == "fillna":
            fill_method_node = _call_argument(node, 1, ("method",))
            fill_method = _literal_value(fill_method_node, self.constants)
            if isinstance(fill_method, str) and fill_method.lower() in self._BACKWARD_FILL_METHODS:
                self._error(node, f"future-dependent fill method `{fill_method}` is forbidden")
        if method in {"diff", "pct_change", "shift"}:
            self._validate_period(node, method)
        if method in {"rolling", "expanding"}:
            self._validate_window(node, method)
        if method in self._TIME_METHODS:
            self._validate_grouping(node, method)

        if isinstance(node.func, ast.Attribute):
            receiver_provenance = self._provenance(node.func.value)
            if method in self._FULL_SAMPLE_AGGREGATES and receiver_provenance in {
                "panel",
                "panel_series",
                "grouped_stock",
            }:
                self._error(node, f"full-sample panel aggregation `{method}` is forbidden")
            if method in {"apply", "transform"} and receiver_provenance == "grouped_stock":
                first_arg = node.args[0] if node.args else None
                aggregate = _literal_value(first_arg, self.constants)
                if aggregate in self._FULL_SAMPLE_AGGREGATES:
                    self._error(
                        node,
                        f"per-stock full-history transform `{aggregate}` is forbidden",
                    )
            if method == "sort_index":
                ascending_node = _call_argument(node, 2, ("ascending",))
                ascending = _literal_value(ascending_node, self.constants)
                if ascending is False:
                    self._error(node, "descending time order is forbidden")

        self.generic_visit(node)


def collect_factor_source_errors(source: str, *, allow_imports: bool = False) -> List[str]:
    normalized = textwrap.dedent(source or "").strip()
    if not normalized:
        return ["factor source is empty"]
    try:
        tree = ast.parse(normalized)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: invalid Python syntax: {exc.msg}"]
    validator = _FactorAstValidator(allow_imports=allow_imports)
    validator.visit(tree)
    return validator.errors


def validate_factor_source(source: str, *, allow_imports: bool = False) -> None:
    errors = collect_factor_source_errors(source, allow_imports=allow_imports)
    if errors:
        raise FactorValidationError("Static factor validation failed:\n- " + "\n- ".join(errors))


_SAFE_BUILTINS: Dict[str, Any] = {
    "Exception": Exception,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def load_restricted_factor_function(source: str, function_name: str = "compute") -> Callable:
    validate_factor_source(source, allow_imports=False)
    environment: Dict[str, Any] = {
        "__builtins__": _SAFE_BUILTINS,
        "math": math,
        "np": np,
        "pd": pd,
        "scipy": scipy,
        "stats": stats,
    }
    compiled = compile(textwrap.dedent(source).strip(), "<generated-factor>", "exec")
    exec(compiled, environment, environment)
    factor_func = environment.get(function_name)
    if not callable(factor_func):
        raise FactorValidationError(f"No callable `{function_name}` found in factor source")
    return factor_func


def _factor_worker(connection, factor_func: Callable, frame: pd.DataFrame) -> None:
    try:
        connection.send(("ok", factor_func(frame)))
    except BaseException as exc:
        connection.send(
            (
                "error",
                f"{type(exc).__name__}: {exc}",
                traceback.format_exc(limit=20),
            )
        )
    finally:
        connection.close()


def run_factor_with_timeout(
    factor_func: Callable,
    frame: pd.DataFrame,
    timeout_seconds: float,
) -> Union[pd.Series, pd.DataFrame]:
    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError("Generated factor execution requires multiprocessing start method `fork`")
    context = mp.get_context("fork")
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_factor_worker,
        args=(child_connection, factor_func, frame),
        daemon=True,
    )
    process.start()
    child_connection.close()
    try:
        if not parent_connection.poll(timeout_seconds):
            process.terminate()
            process.join(timeout=2)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=2)
            raise TimeoutError(f"Factor execution exceeded {timeout_seconds:g}s")
        payload = parent_connection.recv()
    except EOFError as exc:
        raise RuntimeError(
            f"Factor worker exited without a result (exitcode={process.exitcode})"
        ) from exc
    finally:
        parent_connection.close()
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)

    if not payload or payload[0] != "ok":
        message = payload[1] if len(payload) > 1 else "unknown child-process error"
        details = payload[2] if len(payload) > 2 else ""
        raise RuntimeError(f"Error running factor function: {message}\n{details}".strip())
    return payload[1]


def _normalise_frames(
    frames: Union[pd.DataFrame, Sequence[pd.DataFrame]],
) -> List[pd.DataFrame]:
    if isinstance(frames, pd.DataFrame):
        candidates = [frames]
    else:
        candidates = list(frames)
    result = [frame for frame in candidates if isinstance(frame, pd.DataFrame) and not frame.empty]
    if not result:
        raise FactorValidationError("Cannot validate a factor without non-empty input data")
    for frame in result:
        if not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels < 2:
            raise FactorValidationError("Factor input must use a (date, stock_code) MultiIndex")
    return result


def build_temporal_probe(
    frames: Union[pd.DataFrame, Sequence[pd.DataFrame]],
    *,
    max_dates: int = DEFAULT_MAX_DATES,
    max_stocks: int = DEFAULT_MAX_STOCKS,
) -> pd.DataFrame:
    candidates = _normalise_frames(frames)
    all_dates = np.unique(
        np.concatenate(
            [frame.index.get_level_values(0).unique().to_numpy() for frame in candidates]
        )
    )
    all_dates = np.sort(all_dates)
    if len(all_dates) > max_dates:
        positions = np.linspace(0, len(all_dates) - 1, num=max_dates, dtype=int)
        selected_dates = all_dates[np.unique(positions)]
    else:
        selected_dates = all_dates

    stock_counts: Dict[Any, int] = {}
    for frame in candidates:
        counts = frame.index.get_level_values(1).value_counts()
        for stock, count in counts.items():
            stock_counts[stock] = stock_counts.get(stock, 0) + int(count)
    selected_stocks = {
        stock
        for stock, _ in sorted(
            stock_counts.items(),
            key=lambda item: (-item[1], str(item[0])),
        )[:max_stocks]
    }

    parts: List[pd.DataFrame] = []
    for frame in candidates:
        date_values = frame.index.get_level_values(0)
        stock_values = frame.index.get_level_values(1)
        mask = date_values.isin(selected_dates) & stock_values.isin(selected_stocks)
        if mask.any():
            parts.append(frame.loc[mask])
    if not parts:
        raise FactorValidationError("Unable to build a temporal validation probe")
    probe = pd.concat(parts, axis=0).sort_index()
    probe = probe.loc[~probe.index.duplicated(keep="last")]
    return probe


def validate_factor_output(
    frame: pd.DataFrame,
    result: Union[pd.Series, pd.DataFrame],
    *,
    expected_output: str,
    max_nan_fraction: Optional[float],
) -> None:
    if expected_output == "series" and not isinstance(result, pd.Series):
        raise FactorValidationError("Factor output must be a pandas Series")
    if expected_output == "dataframe" and not isinstance(result, pd.DataFrame):
        raise FactorValidationError("Factor output must be a pandas DataFrame")
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        raise FactorValidationError("Factor output must be a pandas Series or DataFrame")
    if not result.index.equals(frame.index):
        raise FactorValidationError("Factor output index must exactly match the input index")

    result_frame = result.to_frame() if isinstance(result, pd.Series) else result
    if result_frame.columns.has_duplicates:
        duplicates = result_frame.columns[result_frame.columns.duplicated()].tolist()
        raise FactorValidationError(f"Factor output contains duplicate columns: {duplicates}")
    non_numeric = result_frame.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise FactorValidationError(f"Factor output contains non-numeric columns: {non_numeric}")
    values = result_frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise FactorValidationError("Factor output contains infinite values")
    if max_nan_fraction is not None:
        nan_fraction = float(np.isnan(values).mean()) if values.size else 1.0
        if nan_fraction > max_nan_fraction:
            raise FactorValidationError(
                f"Factor has too many NaNs ({nan_fraction:.5g} > {max_nan_fraction:.5g})"
            )


def _comparison_arrays(
    full_result: Union[pd.Series, pd.DataFrame],
    truncated_result: Union[pd.Series, pd.DataFrame],
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(full_result, pd.DataFrame) != isinstance(truncated_result, pd.DataFrame):
        raise FactorValidationError("Factor output type changes when future rows are removed")
    if isinstance(full_result, pd.DataFrame):
        if not full_result.columns.equals(truncated_result.columns):
            raise FactorValidationError("Factor columns change when future rows are removed")
        overlap = full_result.loc[truncated_result.index, truncated_result.columns]
        return overlap.to_numpy(dtype=float), truncated_result.to_numpy(dtype=float)
    overlap = full_result.loc[truncated_result.index]
    return overlap.to_numpy(dtype=float), truncated_result.to_numpy(dtype=float)


def _cutoff_positions(n_dates: int, cutoff_count: int = 3) -> List[int]:
    if n_dates < 4:
        return []
    if cutoff_count <= 0:
        raise FactorValidationError("cutoff_count must be positive")
    if cutoff_count != 3:
        candidates = {n_dates - 2}
        for index in range(1, cutoff_count):
            candidates.add(int(round((n_dates - 1) * index / cutoff_count)))
        return sorted(position for position in candidates if 0 < position < n_dates - 1)
    candidates = {
        max(1, int(round((n_dates - 1) * 0.33))),
        max(1, int(round((n_dates - 1) * 0.67))),
        n_dates - 2,
    }
    return sorted(position for position in candidates if 0 < position < n_dates - 1)


def _serializable_cutoff(cutoff: Any) -> Any:
    if isinstance(cutoff, (np.datetime64, pd.Timestamp)):
        return str(pd.Timestamp(cutoff))
    return cutoff.item() if hasattr(cutoff, "item") else cutoff


def validate_point_in_time(
    factor_func: Callable,
    frames: Union[pd.DataFrame, Sequence[pd.DataFrame]],
    *,
    expected_output: str,
    timeout_seconds: float,
    max_dates: int = DEFAULT_MAX_DATES,
    max_stocks: int = DEFAULT_MAX_STOCKS,
    cutoff_count: int = 3,
    tolerance: float = DEFAULT_TOLERANCE,
    max_nan_fraction: Optional[float] = 0.7,
) -> Dict[str, Any]:
    probe = build_temporal_probe(frames, max_dates=max_dates, max_stocks=max_stocks)
    dates = np.sort(probe.index.get_level_values(0).unique())
    if len(dates) < 4:
        raise FactorValidationError("At least four dates are required for point-in-time validation")

    full_result = run_factor_with_timeout(factor_func, probe, timeout_seconds)
    coverage_limit = max_nan_fraction if len(dates) >= 64 else None
    validate_factor_output(
        probe,
        full_result,
        expected_output=expected_output,
        max_nan_fraction=coverage_limit,
    )

    checked_cutoffs: List[Any] = []
    for position in _cutoff_positions(len(dates), cutoff_count=cutoff_count):
        cutoff = dates[position]
        truncated = probe.loc[probe.index.get_level_values(0) <= cutoff].copy()
        truncated_result = run_factor_with_timeout(factor_func, truncated, timeout_seconds)
        validate_factor_output(
            truncated,
            truncated_result,
            expected_output=expected_output,
            max_nan_fraction=None,
        )
        lhs, rhs = _comparison_arrays(full_result, truncated_result)
        equal = np.isclose(lhs, rhs, atol=tolerance, rtol=0.0, equal_nan=True)
        if not np.all(equal):
            mismatch_count = int(equal.size - np.count_nonzero(equal))
            raise FactorValidationError(
                "Future information leakage detected: "
                f"{mismatch_count} earlier values changed at cutoff {cutoff!r}"
            )
        checked_cutoffs.append(_serializable_cutoff(cutoff))

    return {
        "validator_version": VALIDATOR_VERSION,
        "probe_rows": int(len(probe)),
        "probe_dates": int(len(dates)),
        "probe_stocks": int(probe.index.get_level_values(1).nunique()),
        "cutoffs": checked_cutoffs,
        "status": "passed",
    }


__all__ = [
    "DEFAULT_MAX_DATES",
    "DEFAULT_MAX_STOCKS",
    "DEFAULT_TOLERANCE",
    "FactorValidationError",
    "VALIDATOR_VERSION",
    "build_temporal_probe",
    "collect_factor_source_errors",
    "factor_source_hash",
    "load_restricted_factor_function",
    "run_factor_with_timeout",
    "validate_factor_output",
    "validate_factor_source",
    "validate_point_in_time",
]
