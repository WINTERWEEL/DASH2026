import argparse
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from zlib import crc32

import pandas as pd

import copy
import gc
import glob
import logging
import numpy as np
import re
import traceback

from dash.core.manifest import LLMModelConfig
import yaml
try:
    import wandb
except ImportError:
    wandb = None
from dash.data.loading import (
    compute_inference_score_from_test_predictions,
    get_split_date_dict,
    get_search_common_split_names,
    load_prediction_splits,
    read_init_data,
    sample_train_split,
)
from dash.data.pit import validate_pit_dataset
from dash.data.panel import read_prediction_csv
from dash.llm.factors.base import FactorsBase
from dash.llm.state.base import SearchStateBase
from dash.llm.state.legacy import FactorSearchState
from dash.llm.state.models import ReasoningStep
from dash.llm.state.workflow import normalize_verdict_decision_mode
from dash.metrics.metric_schema import MetricSchema, round_metric_schema
from dash.llm.client import LLMConfigurationError, LLMError, OpenAILLM
from dash.search.normal_tree import NormalTree
from dash.search.transition_tree import TransitionTree
from dash.metrics.skill_library import SkillLibrary
from dash.search.map_elites import MAPElite, StateEntry
from dash.search.expansion_memory import StateExpansionMemory
from dash.llm.token_usage import (
    configure_token_usage,
    flush_token_usage_summary,
    get_token_usage_summary,
)

PredictionState = SearchStateBase


def _ensure_series(obj: Any) -> pd.Series:
    if isinstance(obj, pd.DataFrame):
        if obj.shape[1] == 0:
            raise ValueError("Expected non-empty DataFrame for series conversion.")
        return obj.iloc[:, 0]
    if isinstance(obj, pd.Series):
        return obj
    raise TypeError(f"Unsupported type for series conversion: {type(obj)!r}")


def _restore_reasoning_steps(raw_steps: Any) -> List[ReasoningStep]:
    restored: List[ReasoningStep] = []
    for item in raw_steps if isinstance(raw_steps, list) else []:
        if isinstance(item, ReasoningStep):
            restored.append(copy.deepcopy(item))
            continue
        if not isinstance(item, dict):
            continue
        required = ("from_state_id", "observation_id", "hypothesis_id", "solution_id")
        if any(not str(item.get(key) or "").strip() for key in required):
            continue
        restored.append(
            ReasoningStep(
                from_state_id=str(item["from_state_id"]),
                observation_id=str(item["observation_id"]),
                hypothesis_id=str(item["hypothesis_id"]),
                solution_id=str(item["solution_id"]),
                to_state_id=(
                    str(item["to_state_id"])
                    if item.get("to_state_id") is not None
                    else None
                ),
            )
        )
    return restored

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEEPSEEK_OPENAI_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_AZURE_OPENAI_BASE_URL = None
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_METRIC_LIBRARY_BASE_REGISTRY_PATH = os.path.join(
    REPO_ROOT, "dash", "metrics", "skill_registry.json"
)


def _resolve_tree_class(args: argparse.Namespace):
    if bool(getattr(args, "transition_tree_enable", True)):
        return TransitionTree
    return NormalTree


def _bool_arg(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes", "y"}


def _resolve_no_verdict(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "no_verdict", getattr(args, "no_veridict", False)))


def _resolve_no_grounded_verdict(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "no_grounded_verdict", getattr(args, "llm_verdict", False)))


def _resolve_requested_metrics_policy(args: argparse.Namespace) -> str:
    raw_policy = getattr(args, "requested_metrics_policy", "schema_first")
    return TransitionTree._normalize_requested_metrics_policy(raw_policy)


def _hypothesis_verdict_mode(
    no_verdict: bool,
    no_grounded_verdict: bool,
    requested_metrics_policy: str,
) -> str:
    if no_verdict:
        return "none"
    if no_grounded_verdict:
        return "llm_schema_only"
    if requested_metrics_policy == "always":
        return "llm_grounded_always"
    if requested_metrics_policy == "never":
        return "llm_schema_only"
    return "llm_schema_first_grounded_on_uncertain"


def _first_credential(*candidates):
    for source, value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip(), source
    return None, "missing"


def _resolved_llm_settings(args: argparse.Namespace):

    provider = str(getattr(args, "llm_provider", "azure")).strip().lower()
    config_key = getattr(args, "api_key", None)
    if provider == "azure":
        api_key, credential_source = _first_credential(
            ("env:AZURE_OPENAI_API_KEY", os.environ.get("AZURE_OPENAI_API_KEY")),
            ("env:OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY")),
            ("config_or_cli", config_key),
        )
        return args.model, args.base_url, api_key, args.api_version, credential_source
    if provider == "openai":
        api_key, credential_source = _first_credential(
            ("env:OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY")),
            ("config_or_cli", config_key),
        )
        base_url = args.base_url
        if not base_url or base_url == DEFAULT_AZURE_OPENAI_BASE_URL:
            base_url = os.environ.get("OPENAI_BASE_URL")
        return args.model, base_url, api_key, None, credential_source
    if provider == "gemini":
        model = args.model
        if model == "gpt-4.1":
            model = "gemini-2.5-flash"
        api_key, credential_source = _first_credential(
            ("env:GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY")),
            ("config_or_cli", config_key),
        )
        return model, GEMINI_OPENAI_BASE_URL, api_key, None, credential_source
    if provider == "deepseek":
        model = args.model
        if model == "gpt-4.1":
            model = "deepseek-reasoner"
        api_key, credential_source = _first_credential(
            ("env:DEEPSEEK_API_KEY", os.environ.get("DEEPSEEK_API_KEY")),
            ("config_or_cli", config_key),
        )
        base_url = args.base_url
        if not base_url or base_url == DEFAULT_AZURE_OPENAI_BASE_URL:
            base_url = DEEPSEEK_OPENAI_BASE_URL
        return model, base_url, api_key, None, credential_source
    raise ValueError(f"Unsupported llm_provider: {provider}")


def _infer_metric_market_pool(x_path: Optional[str], index_path: Optional[str]) -> str:

    path_context = f"{x_path or ''} {index_path or ''}".upper()
    if "CRYPTO" in path_context:
        return "CRYPTO"
    if "SPY" in path_context:
        return "SPY"
    return "QQQ"


def _resolved_llm_args(args: argparse.Namespace):

    return _resolved_llm_settings(args)[:4]


def _validate_llm_credential(
    provider: str,
    base_url: Optional[str],
    api_key: Optional[str],
    credential_source: str,
) -> None:
    if not api_key:
        env_name = {
            "openai": "OPENAI_API_KEY",
            "azure": "AZURE_OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
        }.get(provider, "the provider API-key environment variable")
        raise LLMConfigurationError(
            f"No API credential is configured for provider={provider!r}. Set {env_name} "
            "or LLM.api_key before starting the experiment."
        )

    is_official_openai = provider == "openai" and (
        not base_url or "api.openai.com" in str(base_url).lower()
    )
    if is_official_openai and not api_key.startswith("sk-"):
        raise LLMConfigurationError(
            "The official OpenAI credential has an invalid format. Expected an "
            f"OpenAI project/user key from {credential_source}; no API request was sent."
        )


def _build_llm(args: argparse.Namespace) -> OpenAILLM:
    provider = str(getattr(args, "llm_provider", "azure")).strip().lower()
    name, base_url, api_key, api_version, credential_source = _resolved_llm_settings(args)
    _validate_llm_credential(provider, base_url, api_key, credential_source)
    llm_cfg = LLMModelConfig(
        name=name,
        base_url=base_url,
        api_key=api_key,
        api_version=api_version,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        retry_delay=args.retry_delay,
        system_message=args.system_message,
        reasoning_effort=args.reasoning_effort,
    )
    llm = OpenAILLM(llm_cfg)
    llm.configured_provider = provider
    llm.provider_name = provider
    llm.credential_source = credential_source
    return llm


def _build_debugger_config(args: argparse.Namespace) -> SimpleNamespace:
    name, base_url, api_key, api_version = _resolved_llm_args(args)
    return SimpleNamespace(
        model=name,
        base_url=base_url,
        api_key=api_key,
        api_version=api_version,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        retry_delay=args.retry_delay,
        reasoning_effort=args.reasoning_effort,
    )

def _build_factorbase_config(
    args: argparse.Namespace,
    output_dir: str,
    train_df: pd.DataFrame,
    inference_df: pd.DataFrame,
    y: pd.Series,
    w: pd.Series,
    factor_label_lag: int,
) -> Dict[str, Any]:
    return {
        "llm_config": _build_debugger_config(args),
        "base_dir": os.path.join(output_dir, "factor_base"),
        "raw_df": train_df,
        "inference_df": inference_df,
        "y": y,
        "w": w,
        "max_clusters": args.max_clusters,
        "max_factors_per_cluster": args.max_factors_per_cluster,
        "ic_threshold": args.ic_threshold,
        "corr_threshold": args.corr_threshold,
        "factor_label_lag": factor_label_lag,
        "factor_debugger_max_attempts": args.factor_debugger_max_attempts,
        "factor_debugger_timeout_seconds": args.factor_debugger_timeout_seconds,
    }


def _state_score(state: PredictionState) -> float:
    score = getattr(state, "score", None)
    if isinstance(score, (int, float)):
        return float(score)
    return float("-inf")


def _summarize_state(state: PredictionState) -> Dict[str, Any]:
    return {
        "state_id": state.state_id,
        "save_path": state.save_path,
        "score": state.score,
        "parent_state_id": state.parent_state_id,
        "parent_solution_id": state.parent_solution_id,
        "whether_execute_success": state.whether_execute_success,
        "num_active_factors": len(state.active_factors or []),
    }


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
def _write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _merge_initial_config(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:

    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _merge_initial_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    if isinstance(overrides.get("model"), dict) and "kwargs" in overrides["model"]:
        merged.setdefault("model", {})["kwargs"] = copy.deepcopy(
            overrides["model"]["kwargs"]
        )
    return merged


def _materialize_initial_codebase(
    args: argparse.Namespace,
    output_dir: str,
) -> tuple[str, str]:

    overrides = getattr(args, "initial_config_overrides", None)
    if not overrides:
        return str(args.code_path), str(args.config_path)
    if not isinstance(overrides, dict):
        raise TypeError("Experiment.initial_config_overrides must be a mapping")

    source_code = Path(args.code_path).expanduser().resolve()
    source_config = Path(args.config_path).expanduser().resolve()
    if not source_code.is_dir():
        raise FileNotFoundError(f"Initial code_path does not exist: {source_code}")
    try:
        relative_config = source_config.relative_to(source_code)
    except ValueError as exc:
        raise ValueError(
            "config_path must be inside code_path when initial_config_overrides is used"
        ) from exc

    target_code = Path(output_dir) / "initial_codebase" / source_code.name
    shutil.copytree(
        source_code,
        target_code,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    target_config = target_code / relative_config
    with source_config.open("r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f) or {}
    if not isinstance(base_config, dict):
        raise TypeError(f"Initial experiment config must be a mapping: {source_config}")
    effective_config = _merge_initial_config(base_config, overrides)
    with target_config.open("w", encoding="utf-8") as f:
        yaml.safe_dump(effective_config, f, sort_keys=False)
    _write_json(
        os.path.join(output_dir, "initial_config_overrides.json"),
        {
            "source_code_path": str(source_code),
            "source_config_path": str(source_config),
            "effective_code_path": str(target_code),
            "effective_config_path": str(target_config),
            "overrides": overrides,
        },
    )
    return str(target_code), str(target_config)


def _read_json_file(path: str) -> Optional[Any]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        logger.warning("Failed to read JSON file: %s", path, exc_info=True)
        return None


def _latest_state_artifact_dir(save_path: str) -> Optional[str]:
    paths = sorted(glob.glob(os.path.join(save_path, "artifacts", "save_*", "state_info.json")))
    if not paths:
        return None
    return os.path.dirname(paths[-1])


def _load_state_from_disk(
    raw_entry: Dict[str, Any],
    state_cls: Any,
    llm: OpenAILLM,
    protocol_config: Dict[str, Any],
    metric_schema_config: Dict[str, Any],
    default_code_path: str,
    default_config_path: str,
) -> Optional[PredictionState]:
    fit_dir = str(raw_entry.get("fit_dir") or "")
    if fit_dir:
        save_path = os.path.dirname(os.path.abspath(fit_dir)) if os.path.basename(fit_dir) == "fit" else os.path.abspath(fit_dir)
    else:
        state_id = str(raw_entry.get("state_id") or "")
        save_path = os.path.abspath(raw_entry.get("save_path") or "")
        if not save_path and state_id == "root":
            save_path = ""
    if not save_path or not os.path.isdir(save_path):
        logger.warning("Resume skipped state %s: save_path missing (%s)", raw_entry.get("state_id"), save_path)
        return None

    artifact_dir = _latest_state_artifact_dir(save_path)
    state_info = _read_json_file(os.path.join(artifact_dir, "state_info.json")) if artifact_dir else {}
    state_info = state_info if isinstance(state_info, dict) else {}
    active_factors = _read_json_file(os.path.join(artifact_dir, "active_factors.json")) if artifact_dir else []
    requested_metrics = _read_json_file(os.path.join(artifact_dir, "requested_metrics.json")) if artifact_dir else None
    metric_schema = _read_json_file(os.path.join(artifact_dir, "metric_schema.json")) if artifact_dir else None

    state_id = str(state_info.get("state_id") or raw_entry.get("state_id") or os.path.basename(save_path))
    code_path = str(state_info.get("code_path") or "")
    if not code_path or not os.path.isdir(code_path):
        local_code_path = os.path.join(save_path, "experiment")
        code_path = local_code_path if os.path.isdir(local_code_path) else default_code_path
    config_path = str(state_info.get("config_path") or "")
    if not config_path or not os.path.isfile(config_path):
        local_config_path = os.path.join(code_path, "config.yaml")
        config_path = local_config_path if os.path.isfile(local_config_path) else default_config_path

    restored_protocol_config = state_info.get("protocol_config")
    if not isinstance(restored_protocol_config, dict) or not restored_protocol_config:
        restored_protocol_config = protocol_config
    if not isinstance(active_factors, list):
        active_factors = []

    state_kwargs = {
        "state_id": state_id,
        "save_path": save_path,
        "code_path": code_path,
        "config_path": config_path,
        "protocol_config": copy.deepcopy(restored_protocol_config),
        "metric_schema_config": copy.deepcopy(metric_schema_config),
        "active_factors": copy.deepcopy(active_factors),
        "parent_state_id": state_info.get("parent_state_id"),
        "reasoning_steps": _restore_reasoning_steps(
            state_info.get("reasoning_steps")
        ),
        "llm": llm,
    }
    state_kwargs["factor_base"] = None

    state = state_cls(**state_kwargs)
    state.prediction_path = fit_dir or os.path.join(save_path, "fit")
    state.parent_solution_id = state_info.get("parent_solution_id")
    state.generated_observation_ids = copy.deepcopy(state_info.get("generated_observation_ids") or [])
    state.status = state_info.get("status", "active")
    state.score = state_info.get("score", raw_entry.get("fitness_score"))
    state.whether_execute_success = bool(state_info.get("whether_execute_success", True))
    state.inference_score = state_info.get("inference_score")
    state.execution_error = state_info.get("execution_error")
    if isinstance(requested_metrics, list):
        state.requested_metrics = requested_metrics
    if isinstance(metric_schema, dict) and metric_schema:
        state.metric_schema = round_metric_schema(metric_schema)
    return state


def _safe_wandb_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _sanitize_wandb_config(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_wandb_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_wandb_config(v) for v in value]
    return str(value)


def _state_metric_summary(state: PredictionState) -> Dict[str, Any]:
    metric_schema = getattr(state, "metric_schema", None)
    if metric_schema is None and getattr(state, "whether_execute_success", False):
        try:
            metric_schema = state.get_metric_schema()
        except Exception:
            logger.warning("Failed to load metric_schema for state %s", state.state_id, exc_info=True)
            metric_schema = {}
    summary = {}
    if isinstance(metric_schema, dict):
        summary = metric_schema.get("summary_scores_across_splits_for_validset") or {}
    return {
        "alpha_strength_score": summary.get("alpha_strength_score"),
        "alpha_purity_score": summary.get("alpha_purity_score"),
        "alpha_robustness_score": summary.get("alpha_robustness_score"),
        "alpha_generalization_score": summary.get("alpha_generalization_score"),
        "summary_score": summary.get("summary_score"),
    }


def _last_reasoning_step_fields(state: PredictionState) -> Dict[str, Optional[str]]:
    steps = getattr(state, "reasoning_steps", None) or []
    if not steps:
        return {
            "observation_id": None,
            "hypothesis_id": None,
            "solution_id": None,
        }
    last_step = steps[-1]
    return {
        "observation_id": getattr(last_step, "observation_id", None),
        "hypothesis_id": getattr(last_step, "hypothesis_id", None),
        "solution_id": getattr(last_step, "solution_id", None),
    }


def _build_state_wandb_record(
    state: PredictionState,
    iteration: int,
    root_state_id: Optional[str] = None,
    source_root_state_id: Optional[str] = None,
) -> Dict[str, Any]:
    record = {
        "iteration": iteration,
        "state_id": state.state_id,
        "root_state_id": root_state_id,
        "source_root_state_id": source_root_state_id,
        "parent_state_id": state.parent_state_id,
        "parent_solution_id": state.parent_solution_id,
        "whether_execute_success": state.whether_execute_success,
        "score": state.score,
        "num_active_factors": len(state.active_factors or []),
        "save_path": state.save_path,
        "prediction_path": state.prediction_path,
        "execution_error": state.execution_error,
        "num_reasoning_steps": len(state.reasoning_steps or []),
    }
    record.update(_last_reasoning_step_fields(state))
    record.update(_state_metric_summary(state))
    inference_score = getattr(state, "inference_score", None)
    if isinstance(inference_score, dict):
        for k, v in inference_score.items():
            record[f"in_{k}"] = v
    return record


class _WandbTracker:
    def __init__(
        self,
        enabled: bool,
        output_dir: str,
        manifest: Dict[str, Any],
        experiment_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.output_dir = output_dir
        self.run = None
        self.state_table = None
        self.snapshot_table = None
        self._state_columns: List[str] = []
        self._snapshot_columns: List[str] = []

        if not self.enabled:
            return
        if wandb is None:
            raise RuntimeError("use_wandb=True but wandb is not installed.")

        run_name = os.path.basename(os.path.normpath(output_dir)) or "dash-run"
        project = os.environ.get("WANDB_PROJECT", "QAgent0413")
        wandb_config = _sanitize_wandb_config(copy.deepcopy(experiment_config or {}))
        wandb_config["_runtime"] = _sanitize_wandb_config(copy.deepcopy(manifest))
        self.run = wandb.init(
            project=project,
            name=run_name,
            dir=output_dir,
            config=wandb_config,
        )
        if self.run is not None:
            self.run.config.update(manifest, allow_val_change=True)

    def _ensure_state_table(self, record: Dict[str, Any]) -> None:
        if self.state_table is None:
            self._state_columns = list(record.keys())
            self.state_table = wandb.Table(columns=self._state_columns)

    def _ensure_snapshot_table(self, record: Dict[str, Any]) -> None:
        if self.snapshot_table is None:
            self._snapshot_columns = list(record.keys())
            self.snapshot_table = wandb.Table(columns=self._snapshot_columns)

    def log_state(
        self,
        state: PredictionState,
        iteration: int,
        root_state_id: Optional[str] = None,
        source_root_state_id: Optional[str] = None,
    ) -> None:
        if self.run is None:
            return
        record = _build_state_wandb_record(
            state=state,
            iteration=iteration,
            root_state_id=root_state_id,
            source_root_state_id=source_root_state_id,
        )
        self._ensure_state_table(record)
        row = [_safe_wandb_value(record.get(col)) for col in self._state_columns]
        self.state_table.add_data(*row)

        payload = {f"state/{k}": _safe_wandb_value(v) for k, v in record.items()}
        self.run.log(payload)


    def log_map_snapshot(
        self,
        iteration: int,
        snapshot: Dict[str, Any],
        map_snapshot_path: str,
        n_candidates: int,
        n_admitted: int,
    ) -> None:
        if self.run is None:
            return
        record = {
            "iteration": iteration,
            "archive_size": snapshot.get("archive_size"),
            "num_occupied_cells": snapshot.get("num_occupied_cells"),
            "strength_threshold": snapshot.get("strength_threshold"),
            "diversity_threshold": snapshot.get("diversity_threshold"),
            "num_total_candidates": n_candidates,
            "num_admitted_to_archive": n_admitted,
            "map_snapshot_path": map_snapshot_path,
        }
        self._ensure_snapshot_table(record)
        row = [_safe_wandb_value(record.get(col)) for col in self._snapshot_columns]
        self.snapshot_table.add_data(*row)

        payload = {f"map_elite/{k}": _safe_wandb_value(v) for k, v in record.items()}
        self.run.log(payload)

        artifact = wandb.Artifact(
            name=f"map-elite-snapshot-iter-{iteration:03d}",
            type="map_elite_snapshot",
        )
        artifact.add_file(
            map_snapshot_path,
            name=f"iter_{iteration:03d}/map_elite_snapshot.json",
        )
        self.run.log_artifact(artifact)

    def finish(self) -> None:
        if self.run is None:
            return
        if self.state_table is not None:
            artifact = wandb.Artifact(name="state_records", type="table")
            artifact.add(self.state_table, "state_records")
            self.run.log_artifact(artifact)
        if self.snapshot_table is not None:
            artifact = wandb.Artifact(name="map_elite_snapshots", type="table")
            artifact.add(self.snapshot_table, "map_elite_snapshots")
            self.run.log_artifact(artifact)
        self.run.finish()


logger = logging.getLogger(__name__)


def _load_yaml_dict(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _copy_yaml_to_output(config_path: str, output_dir: str) -> Optional[str]:
    if not config_path:
        return None
    resolved_path = os.path.abspath(config_path)
    if not os.path.isfile(resolved_path):
        return None
    with open(resolved_path, "r", encoding="utf-8") as f:
        raw_yaml = f.read()
    target_path = os.path.join(output_dir, os.path.basename(resolved_path))
    _write_text(target_path, raw_yaml)
    return target_path


def _persist_input_config_yaml(args: argparse.Namespace, output_dir: str) -> Optional[str]:
    input_config_path = getattr(args, "input_config_yaml_path", None)
    raw_yaml = getattr(args, "input_config_yaml_content", None)
    if not input_config_path or not isinstance(raw_yaml, str):
        return None
    target_path = os.path.join(output_dir, os.path.basename(os.path.abspath(input_config_path)))
    _write_text(target_path, raw_yaml)
    return target_path


def _normalize_protocol_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    protocol = copy.deepcopy(raw or {})
    dataset_cfg = protocol.get("dataset")
    if isinstance(dataset_cfg, dict) and "dataset" in dataset_cfg and len(dataset_cfg) == 1:
        nested = dataset_cfg.get("dataset")
        if isinstance(nested, dict):
            protocol["dataset"] = nested
            dataset_cfg = nested
    if isinstance(dataset_cfg, dict) and "inference_range" in dataset_cfg and "evaluate_range" not in dataset_cfg:
        dataset_cfg["evaluate_range"] = dataset_cfg.pop("inference_range")
    return protocol


def _infer_window_years(date_range: List[int]) -> int:
    if not isinstance(date_range, list) or len(date_range) != 2:
        raise ValueError(f"Expected [start, end] date range, got: {date_range!r}")
    start_year = int(str(int(date_range[0]))[:4])
    end_year = int(str(int(date_range[1]))[:4])
    return max(1, end_year - start_year + 1)


def _refresh_state_protocol_config(state: PredictionState, protocol_config: Dict[str, Any]) -> None:
    state.protocol_config = copy.deepcopy(protocol_config)
    state.split_date_dict = get_split_date_dict(state.protocol_config)


def _build_resampled_root_state(
    state: PredictionState,
    args: argparse.Namespace,
    iteration: int,
) -> PredictionState:


    if not getattr(args, "whether_sample_split", False):
        return state

    seed = crc32(f"{iteration}:{state.state_id}".encode("utf-8")) & 0xFFFFFFFF
    sampled_variable_splits = sample_train_split(
        sample_start_date=args.variable_split_sample_date_range[0],
        sample_end_date=args.variable_split_sample_date_range[1],
        start_date=args.variable_split_clip_date_range[0],
        end_date=args.variable_split_clip_date_range[1],
        train_year=args.train_year,
        valid_year=args.valid_year,
        n=args.num_variable_splits,
        random_state=seed,
        min_valid_start_separation_days=getattr(
            args, "min_variable_valid_start_separation_days", 0
        ),
    )
    if not sampled_variable_splits:
        logger.warning(
            "Variable split resampling returned empty result for state %s; keeping existing splits.",
            state.state_id,
        )
        return state

    updated_protocol_config = copy.deepcopy(state.protocol_config)
    updated_protocol_config.setdefault("dataset", {}).setdefault("splits", {}).setdefault("search", {})["variable"] = sampled_variable_splits
    state_cls = state.__class__
    state_kwargs = {
        "state_id": f"{state.state_id}_iter{iteration:03d}_root",
        "save_path": os.path.join(
            os.path.abspath(args.output_dir),
            "iterations",
            f"iter_{iteration:03d}",
            "sampled_roots",
            state.state_id,
        ),
        "code_path": state.code_path,
        "config_path": state.config_path,
        "protocol_config": updated_protocol_config,
        "metric_schema_config": copy.deepcopy(state.metric_schema_config),
        "active_factors": copy.deepcopy(state.active_factors),
        "parent_state_id": state.parent_state_id,
        "reasoning_steps": copy.deepcopy(state.reasoning_steps),
        "llm": state.llm,
    }
    if hasattr(state, "factor_base"):
        state_kwargs["factor_base"] = copy.deepcopy(state.factor_base)
    updated_root_state = state_cls(**state_kwargs)
    result = updated_root_state.execute_running()
    if result is None:
        updated_root_state.whether_execute_success = False
        execute_error_path = os.path.join(updated_root_state.save_path, "execute_error.log")
        if os.path.exists(execute_error_path):
            with open(execute_error_path, "r", encoding="utf-8") as f:
                updated_root_state.execution_error = f.read()
        updated_root_state.save_state_artifacts()
        logger.warning(
            "Iteration %d sampled root %s execution failed; fallback to original root %s.",
            iteration,
            updated_root_state.state_id,
            state.state_id,
        )
        return state
    updated_root_state.save_state_artifacts()
    logger.info(
        "Iteration %d created sampled root %s from %s with %d variable splits and seed=%d",
        iteration,
        updated_root_state.state_id,
        state.state_id,
        len(sampled_variable_splits),
        seed,
    )
    return updated_root_state


def _state_has_fit_outputs(state: PredictionState) -> bool:
    fit_dir = getattr(state, "prediction_path", "")
    if not fit_dir or not os.path.isdir(fit_dir):
        return False
    for _, _, files in os.walk(fit_dir):
        if any(name.endswith(".csv") for name in files):
            return True
    return False


def _compute_map_elite_summary_from_common_splits(
    state: PredictionState,
) -> Optional[Dict[str, Any]]:
    common_split_names = get_search_common_split_names(state.protocol_config)
    if not common_split_names:
        return None

    metric_schema = state.get_metric_schema()
    if not isinstance(metric_schema, dict):
        return None

    all_splits = metric_schema.get("splits")
    if not isinstance(all_splits, dict):
        return None

    common_splits = {
        split_name: copy.deepcopy(all_splits[split_name])
        for split_name in common_split_names
        if split_name in all_splits
    }
    if not common_splits:
        return None

    helper = MetricSchema(date_range={}, data_dict={}, **state.metric_schema_config)
    cross = helper._compute_cross_split_summary(common_splits)
    return helper._compute_global_scores(common_splits, cross)


def _load_map_elite_yhat_from_common_splits(
    fit_dir: str,
    common_split_names: List[str],
) -> pd.DataFrame:

    frames: List[pd.DataFrame] = []
    for split_name in common_split_names:
        for subset in ("train", "valid"):
            split_df = _load_prediction_subset(fit_dir, split_name, subset)
            if split_df is None or split_df.empty:
                continue
            split_df = split_df.loc[
                (split_df["weight"] == 1) & np.isfinite(split_df["yhat"])
            ]
            frames.append(
                split_df.reset_index()[["date", "stock_code", "yhat"]].copy()
            )
    if not frames:
        return pd.DataFrame(columns=["date", "stock_code", "yhat"])
    return pd.concat(frames, ignore_index=True)


def _try_add_to_archive(archive: MAPElite, state: PredictionState) -> bool:

    if getattr(state, "whether_execute_success", True) is False:
        return False
    try:
        if not _state_has_fit_outputs(state):
            return False
        summary = _compute_map_elite_summary_from_common_splits(state)
        if not isinstance(summary, dict) or not summary:
            return False
        needed = ["alpha_strength_score", "alpha_purity_score",
                   "alpha_robustness_score", "alpha_generalization_score"]
        if any(summary.get(k) is None for k in needed):
            return False
        fit_dir = getattr(state, "prediction_path", "")
        if not os.path.isdir(fit_dir):
            return False
        return archive.add(state.state_id, summary, fit_dir)
    except Exception as e:
        logger.warning("Failed to add %s to MAP-Elite archive: %s", state.state_id, e)
        return False


def _completed_iteration_numbers(output_dir: str) -> List[int]:
    iterations_dir = os.path.join(output_dir, "iterations")
    if not os.path.isdir(iterations_dir):
        return []
    completed: List[int] = []
    for name in os.listdir(iterations_dir):
        match = re.fullmatch(r"iter_(\d+)", name)
        if not match:
            continue
        iteration_dir = os.path.join(iterations_dir, name)
        if (
            os.path.isfile(os.path.join(iteration_dir, "iteration_summary.json"))
            and os.path.isfile(os.path.join(iteration_dir, "map_elite_snapshot.json"))
        ):
            completed.append(int(match.group(1)))
    return sorted(completed)


def _load_iteration_summaries(output_dir: str, last_completed_iteration: int) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for iteration in range(1, last_completed_iteration + 1):
        path = os.path.join(output_dir, "iterations", f"iter_{iteration:03d}", "iteration_summary.json")
        payload = _read_json_file(path)
        if isinstance(payload, dict):
            summaries.append(payload)
    return summaries


def _load_root_state_for_resume(
    output_dir: str,
    state_cls: Any,
    llm: OpenAILLM,
    protocol_config: Dict[str, Any],
    metric_schema_config: Dict[str, Any],
    default_code_path: str,
    default_config_path: str,
) -> Optional[PredictionState]:
    root_save_path = os.path.join(output_dir, "states", "root")
    root_fit_dir = os.path.join(root_save_path, "fit")
    if not os.path.isdir(root_save_path):
        return None
    return _load_state_from_disk(
        raw_entry={"state_id": "root", "fit_dir": root_fit_dir},
        state_cls=state_cls,
        llm=llm,
        protocol_config=protocol_config,
        metric_schema_config=metric_schema_config,
        default_code_path=default_code_path,
        default_config_path=default_config_path,
    )


def _load_resume_snapshot(output_dir: str, iteration: int) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    if iteration <= 0:
        return None, None
    path = os.path.join(output_dir, "iterations", f"iter_{iteration:03d}", "map_elite_snapshot.json")
    payload = _read_json_file(path)
    return (payload if isinstance(payload, dict) else None), path


def _restore_state_registry_from_snapshot(
    snapshot: Dict[str, Any],
    state_cls: Any,
    llm: OpenAILLM,
    protocol_config: Dict[str, Any],
    metric_schema_config: Dict[str, Any],
    default_code_path: str,
    default_config_path: str,
) -> Dict[str, PredictionState]:
    registry: Dict[str, PredictionState] = {}
    raw_states = snapshot.get("all_states") or {}
    if not isinstance(raw_states, dict):
        return registry
    for raw_entry in raw_states.values():
        if not isinstance(raw_entry, dict):
            continue
        state = _load_state_from_disk(
            raw_entry=raw_entry,
            state_cls=state_cls,
            llm=llm,
            protocol_config=protocol_config,
            metric_schema_config=metric_schema_config,
            default_code_path=default_code_path,
            default_config_path=default_config_path,
        )
        if state is not None:
            registry[state.state_id] = state
    return registry


def _load_prediction_subset(
    prediction_path: str,
    split_name: str,
    subset_name: str,
) -> pd.DataFrame:
    subset_dir = os.path.join(prediction_path, split_name, subset_name)
    if not os.path.isdir(subset_dir):
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    for path in sorted(glob.glob(os.path.join(subset_dir, "*.csv"))):
        df = read_prediction_csv(path)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        rename_map = {}
        if "pred" in df.columns and "yhat" not in df.columns:
            rename_map["pred"] = "yhat"
        if "label" in df.columns and "y" not in df.columns:
            rename_map["label"] = "y"
        if "w" in df.columns and "weight" not in df.columns:
            rename_map["w"] = "weight"
        if rename_map:
            df = df.rename(columns=rename_map)
        required = {"date", "stock_code", "yhat", "y"}
        if not required.issubset(df.columns):
            continue
        if "weight" not in df.columns:
            df["weight"] = 1.0
        frames.append(df[["date", "stock_code", "yhat", "y", "weight"]])

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    for column in ("date", "yhat", "y", "weight"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=["date", "stock_code", "yhat", "y"])
    result["date"] = result["date"].astype(int)
    return result.set_index(["date", "stock_code"]).sort_index()


def _score_prediction_frame(
    predictions: pd.DataFrame,
    min_obs_per_day: int = 30,
    eps: float = 1e-9,
) -> Optional[Dict[str, Any]]:
    if predictions.empty:
        return None
    active = predictions[predictions["weight"] == 1][["y", "yhat"]].dropna()
    daily_ic: List[float] = []
    daily_rank_ic: List[float] = []
    for _, group in active.groupby(level="date"):
        if len(group) < min_obs_per_day:
            continue
        y = group["y"].astype(float)
        yhat = group["yhat"].astype(float)
        if y.std(ddof=0) < eps or yhat.std(ddof=0) < eps:
            continue
        ic = float(yhat.corr(y, method="pearson"))
        rank_ic = float(yhat.corr(y, method="spearman"))
        if np.isfinite(ic):
            daily_ic.append(ic)
        if np.isfinite(rank_ic):
            daily_rank_ic.append(rank_ic)
    if not daily_ic or not daily_rank_ic:
        return None

    def _mean(values: List[float]) -> float:
        return float(np.mean(values))

    def _ir(values: List[float]) -> Optional[float]:
        std = float(np.std(values, ddof=0))
        return None if std < eps else float(np.mean(values) / std)

    return {
        "ic_mean": _mean(daily_ic),
        "rank_ic_mean": _mean(daily_rank_ic),
        "icir": _ir(daily_ic),
        "rank_icir": _ir(daily_rank_ic),
        "n_valid_rows": int(len(active)),
        "n_valid_days": int(active.index.get_level_values("date").nunique()),
    }


def _evaluate_common_validation_state(
    state: PredictionState,
    common_split_names: List[str],
) -> Optional[Dict[str, Any]]:

    if not common_split_names:
        return None

    split_results: Dict[str, Dict[str, Any]] = {}
    for split_name in common_split_names:
        predictions = _load_prediction_subset(state.prediction_path, split_name, "valid")
        score = _score_prediction_frame(predictions)
        if score is not None:
            split_results[split_name] = score

    if not split_results:
        return None

    ic_mean = float(np.mean([score["ic_mean"] for score in split_results.values()]))
    rank_ic_mean = float(
        np.mean([score["rank_ic_mean"] for score in split_results.values()])
    )
    icir_values = [
        score["icir"] for score in split_results.values() if score["icir"] is not None
    ]
    rank_icir_values = [
        score["rank_icir"]
        for score in split_results.values()
        if score["rank_icir"] is not None
    ]
    return round_metric_schema(
        {
            "split_names": list(split_results),
            "splits": split_results,
            "ic_mean": ic_mean,
            "rank_ic_mean": rank_ic_mean,
            "icir": float(np.mean(icir_values)) if icir_values else None,
            "rank_icir": float(np.mean(rank_icir_values)) if rank_icir_values else None,
            "strength_score": ic_mean + rank_ic_mean,
            "n_valid_rows": int(
                sum(score["n_valid_rows"] for score in split_results.values())
            ),
            "n_valid_days": int(
                sum(score["n_valid_days"] for score in split_results.values())
            ),
        }
    )


def _new_common_validation_early_stop_state(
    enabled: bool,
    patience: int,
    min_delta: float,
) -> Dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "metric": "strength_score",
        "patience": max(1, int(patience)),
        "min_delta": max(0.0, float(min_delta)),
        "best_score": None,
        "best_iteration": None,
        "bad_iterations": 0,
        "stopped": False,
        "stop_iteration": None,
    }


def _update_common_validation_early_stop(
    state: Dict[str, Any],
    score: Optional[float],
    iteration: int,
) -> bool:
    if score is None or not np.isfinite(score):
        return False
    score = float(score)
    best_score = state.get("best_score")
    improved = best_score is None or score > float(best_score) + state["min_delta"]
    if improved:
        state["best_score"] = score
        state["best_iteration"] = int(iteration)
        state["bad_iterations"] = 0
    else:
        state["bad_iterations"] = int(state.get("bad_iterations", 0)) + 1
    should_stop = bool(state["enabled"]) and state["bad_iterations"] >= state["patience"]
    state["stopped"] = should_stop
    state["stop_iteration"] = int(iteration) if should_stop else None
    return improved


def select_best_state_from_map_snapshot(
    snapshot: Dict[str, Any],
) -> tuple[Optional[SimpleNamespace], Optional[Dict[str, Any]]]:

    def numeric(record: Dict[str, Any], key: str) -> float:
        try:
            value = float(record.get(key))
            return value if np.isfinite(value) else float("-inf")
        except (TypeError, ValueError):
            return float("-inf")

    records = list((snapshot.get("all_states") or {}).values())
    if not records:
        records = [
            state
            for cell in snapshot.get("cells", [])
            for state in (cell.get("states") or [])
        ]
    eligible = [
        record for record in records
        if str(record.get("state_id") or "")
        and np.isfinite(numeric(record, "fitness_score"))
        and np.isfinite(numeric(record, "strength_score"))
        and os.path.isdir((record.get("fit_dir") or "").strip())
    ]
    if not eligible:
        return None, None
    selected = max(eligible, key=lambda record: (
        numeric(record, "fitness_score"),
        numeric(record, "strength_score"),
        str(record["state_id"]),
    ))
    fit_dir = selected["fit_dir"].strip()
    state_id = str(selected["state_id"])
    fitness = numeric(selected, "fitness_score")
    state = SimpleNamespace(
        state_id=state_id, prediction_path=fit_dir, save_path=fit_dir,
        whether_execute_success=True, score=fitness,
    )
    details = {
        "state_id": state_id,
        "cell": selected.get("cell"),
        "strength_score": numeric(selected, "strength_score"),
        "fitness_score": fitness,
        "diversity_score": numeric(selected, "diversity_score"),
        "selection_score": fitness,
        "fit_dir": fit_dir,
    }
    return state, details


def _materialize_best_state(
    *,
    snapshot: Dict[str, Any],
    output_dir: str,
    common_split_names: List[str],
    evaluate_range: List[int],
    fallback_state: Optional[PredictionState] = None,
) -> Optional[Dict[str, Any]]:

    state, detail = select_best_state_from_map_snapshot(snapshot)
    fallback = False
    if state is None and fallback_state is not None:
        fit_dir = getattr(fallback_state, "prediction_path", "")
        if getattr(fallback_state, "whether_execute_success", False) and os.path.isdir(fit_dir):
            state = fallback_state
            detail = {
                "state_id": fallback_state.state_id,
                "fit_dir": fit_dir,
                "fitness_score": None,
                "strength_score": None,
                "diversity_score": None,
                "cell": None,
            }
            fallback = True
    selection = {
        "output_selection": "best_state",
        "method": "global_best_archive_fitness",
        "selection_score_type": "fitness",
        "root_fallback": fallback,
        "selected": [detail] if detail is not None else [],
    }
    _write_json(os.path.join(output_dir, "best_state_selection.json"), selection)
    if state is None:
        _write_json(os.path.join(output_dir, "best_state.json"), None)
        return None

    fit_dir = os.path.abspath(state.prediction_path)
    state_dir = os.path.dirname(fit_dir) if os.path.basename(fit_dir) == "fit" else fit_dir
    artifact_dir = _latest_state_artifact_dir(state_dir)
    state_info = (
        _read_json_file(os.path.join(artifact_dir, "state_info.json")) if artifact_dir else {}
    ) or {}
    common_eval = _evaluate_common_validation_state(state, common_split_names)

    evaluation = {}
    evaluation_error = None
    try:
        evaluation = compute_inference_score_from_test_predictions(
            fit_dir,
            test_start_date=int(evaluate_range[0]),
            test_end_date=int(evaluate_range[1]),
        ) or {}
    except Exception as exc:
        evaluation_error = str(exc)
        logger.warning("Best-state OOD evaluation failed for %s: %s", state.state_id, exc)
    result = {
        **detail,
        "output_selection": "best_state",
        "selection_score_type": "fitness",
        "root_fallback": fallback,
        "state_dir": state_dir,
        "fit_dir": fit_dir,
        "prediction_path": fit_dir,
        "artifact_dir": artifact_dir,
        "code_path": state_info.get("code_path") or getattr(state, "code_path", None),
        "config_path": state_info.get("config_path") or getattr(state, "config_path", None),
        "common_validation_eval": common_eval,
        "ood_eval": evaluation,
        "ood_evaluation_error": evaluation_error,
    }
    _write_json(os.path.join(output_dir, "best_state.json"), result)
    return result


def _validate_resume_output_mode(output_dir: str) -> None:
    previous = _read_json_file(os.path.join(output_dir, "manifest.json"))
    if not isinstance(previous, dict):
        return

    if previous.get("output_selection") == "best_state" or previous.get("ensemble_enabled") is False:
        return
    raise ValueError(
        "Cannot resume a legacy ensemble run after ensemble removal; "
        "use a fresh output_dir to avoid mixing token checkpoint selection policies."
    )


def _materialize_token_checkpoint(
    *,
    archive: MAPElite,
    output_dir: str,
    token_budget: int,
    trigger: Dict[str, Any],
    common_split_names: List[str],
    evaluate_range: List[int],
    fallback_state: Optional[PredictionState] = None,
) -> Dict[str, Any]:

    checkpoint_dir = os.path.join(output_dir, "token_checkpoints", str(int(token_budget)))
    snapshot = archive.snapshot()
    _write_json(os.path.join(checkpoint_dir, "map_elite_snapshot.json"), snapshot)
    best_state = _materialize_best_state(
        snapshot=snapshot,
        output_dir=checkpoint_dir,
        common_split_names=common_split_names,
        evaluate_range=evaluate_range,
        fallback_state=fallback_state,
    )
    checkpoint = {
        "token_budget": int(token_budget),
        "checkpoint_semantics": "first_completed_solution_at_or_above_budget",
        "trigger": copy.deepcopy(trigger),
        "archive_size": int(snapshot.get("archive_size", 0)),
        "map_elite_snapshot_path": "map_elite_snapshot.json",
        "output_selection": "best_state",
        "best_state_selection_path": "best_state_selection.json",
        "best_state_path": "best_state.json",
        "best_state": best_state,
    }
    _write_json(os.path.join(checkpoint_dir, "checkpoint.json"), checkpoint)
    return checkpoint


def _reuse_token_checkpoint(
    *,
    output_dir: str,
    token_budget: int,
    trigger: Dict[str, Any],
    source_checkpoint: Dict[str, Any],
) -> Dict[str, Any]:

    source_budget = int(source_checkpoint["token_budget"])
    source_dir = os.path.join(output_dir, "token_checkpoints", str(source_budget))
    checkpoint_dir = os.path.join(output_dir, "token_checkpoints", str(int(token_budget)))
    for filename in ("map_elite_snapshot.json", "best_state_selection.json", "best_state.json"):
        source_path = os.path.join(source_dir, filename)
        if os.path.isfile(source_path):
            _write_json(os.path.join(checkpoint_dir, filename), _read_json_file(source_path))

    checkpoint = copy.deepcopy(source_checkpoint)
    checkpoint["token_budget"] = int(token_budget)
    checkpoint["trigger"] = copy.deepcopy(trigger)
    checkpoint["best_state_reused_from_token_budget"] = source_budget
    _write_json(os.path.join(checkpoint_dir, "checkpoint.json"), checkpoint)
    return checkpoint


def initialize_initial_state(
    args: argparse.Namespace,
    output_dir: str,
    factorbase_config: Dict[str, Any],
    llm: OpenAILLM,
    protocol_config: Dict[str, Any],
    metric_schema_config: Optional[Dict[str, Any]] = None,
) -> PredictionState:
    state_cls = FactorSearchState
    initial_code_path, initial_config_path = _materialize_initial_codebase(
        args, output_dir
    )
    state_kwargs = {
        "state_id": "root",
        "save_path": os.path.join(output_dir, "states", "root"),
        "code_path": initial_code_path,
        "config_path": initial_config_path,
        "protocol_config": copy.deepcopy(protocol_config),
        "metric_schema_config": metric_schema_config or {},
        "active_factors": [],
        "llm": llm,
    }
    state_kwargs["factor_base"] = FactorsBase(**factorbase_config)
    initial_state = state_cls(**state_kwargs)
    result = initial_state.execute_running()
    if result is None:
        raise RuntimeError("Initial state execution failed.")
    initial_state.save_state_artifacts()
    return initial_state


def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    min_factors = int(args.min_factors)
    max_factors = int(args.max_factors)
    if min_factors <= 0 or max_factors <= 0:
        raise ValueError("min_factors and max_factors must be positive")
    if min_factors > max_factors:
        raise ValueError("min_factors cannot exceed max_factors")
    output_dir = os.path.abspath(args.output_dir)
    resume_requested = bool(getattr(args, "resume", False))
    if resume_requested and not os.path.isdir(output_dir):
        raise ValueError(f"resume=True requires an existing output_dir: {output_dir}")
    if resume_requested:
        _validate_resume_output_mode(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    whether_count_token = bool(getattr(args, "whether_count_token", False))
    search_stop_tokens = max(0, int(getattr(args, "search_stop_tokens", 0) or 0))
    token_checkpoints = sorted(
        {
            int(value)
            for value in (getattr(args, "token_checkpoints", None) or [])
            if int(value) > 0
        }
    )
    if (search_stop_tokens or token_checkpoints) and not whether_count_token:
        raise ValueError(
            "search_stop_tokens and token_checkpoints require whether_count_token=True"
        )
    configure_token_usage(whether_count_token, output_dir=output_dir, reset=not resume_requested)
    copied_input_config_yaml_path = _persist_input_config_yaml(args, output_dir)
    state_cls = FactorSearchState
    tree_cls_selected = _resolve_tree_class(args)

    protocol_from_args = getattr(args, "protocol_config", None)
    if not isinstance(protocol_from_args, dict) or not protocol_from_args:
        raise ValueError("run_experiment requires args.protocol_config loaded from CONFIG.YAML.")
    protocol_config = _normalize_protocol_config(protocol_from_args)
    dataset_cfg = protocol_config.get("dataset") or {}
    from experiments.base.label_boundary import POLICY_VERSION, validate_label_protocol

    validate_label_protocol(dataset_cfg)
    boundary_policy = {"version": POLICY_VERSION, "dataset": dataset_cfg}
    boundary_path = os.path.join(output_dir, "label_boundary_policy.json")
    if resume_requested:
        if not os.path.isfile(boundary_path):
            raise ValueError("Cannot resume a run without label-boundary provenance; use a new output_dir")
        with open(boundary_path, "r", encoding="utf-8") as handle:
            if json.load(handle) != boundary_policy:
                raise ValueError("Label-boundary policy or dataset changed; use a new output_dir")
    else:
        _write_json(boundary_path, boundary_policy)

    # Validate the chosen bins before dataset loading, LLM calls or training.
    map_elite_common_split_names = get_search_common_split_names(protocol_config)
    archive = MAPElite(
        generalization_edges=args.map_generalization_edges,
        purity_edges=args.map_purity_edges,
        robustness_edges=args.map_robustness_edges,
        strength_threshold=args.map_strength_threshold,
        diversity_threshold=args.map_diversity_threshold,
        w_strength=args.map_w_strength,
        w_diversity=args.map_w_diversity,
        load_yhat_fn=lambda fit_dir: _load_map_elite_yhat_from_common_splits(
            fit_dir, map_elite_common_split_names
        ),
    )

    x_path = getattr(args, "x_path", None) or dataset_cfg.get("x_path")
    y_path = getattr(args, "y_path", None) or dataset_cfg.get("y_path")
    w_path = getattr(args, "w_path", None) or dataset_cfg.get("w_path")
    search_range = getattr(args, "search_range", None) or dataset_cfg.get("search_range")
    evaluate_range = getattr(args, "evaluate_range", None) or dataset_cfg.get("evaluate_range")
    index_path = getattr(args, "index_path", None) or dataset_cfg.get("index_path")
    missing_dataset_keys = [
        key for key, value in {
            "x_path": x_path,
            "y_path": y_path,
            "w_path": w_path,
            "search_range": search_range,
            "evaluate_range": evaluate_range,
            "index_path": index_path,
        }.items()
        if value is None
    ]
    if missing_dataset_keys:
        raise ValueError(
            "Missing dataset settings required by run_experiment: "
            + ", ".join(missing_dataset_keys)
        )

    pit_validation = validate_pit_dataset(dataset_cfg)
    if pit_validation.get("enabled"):
        _write_json(
            os.path.join(output_dir, "pit_dataset_validation.json"),
            pit_validation,
        )
        logging.getLogger(__name__).info(
            "Validated PIT dataset: %d rows, %d entities, daily universe %d-%d.",
            pit_validation["rows"],
            pit_validation["entity_count"],
            pit_validation["daily_members_min"],
            pit_validation["daily_members_max"],
        )

    provider = str(getattr(args, "llm_provider", "azure")).strip().lower()
    resolved_model, _, _, _, credential_source = _resolved_llm_settings(args)
    preflight_path = os.path.join(output_dir, "llm_preflight.json")
    try:
        llm = _build_llm(args)
        llm.preflight()
    except Exception as exc:
        safe_message = (
            str(exc)
            if isinstance(exc, LLMError)
            else f"Unexpected LLM initialization failure ({type(exc).__name__})."
        )
        _write_json(
            preflight_path,
            {
                "status": "failed",
                "provider": provider,
                "model": resolved_model,
                "credential_source": credential_source,
                "error_type": type(exc).__name__,
                "error": safe_message,
                "data_or_model_execution_started": False,
            },
        )
        flush_token_usage_summary()
        raise
    _write_json(
        preflight_path,
        {
            "status": "passed",
            "provider": provider,
            "model": resolved_model,
            "credential_source": credential_source,
            "data_or_model_execution_started": False,
        },
    )
    no_verdict = _resolve_no_verdict(args)
    no_grounded_verdict = _resolve_no_grounded_verdict(args)
    if no_verdict and no_grounded_verdict:
        raise ValueError("Set only one of no_verdict and no_grounded_verdict.")
    requested_metrics_policy = _resolve_requested_metrics_policy(args)
    verdict_decision_mode = normalize_verdict_decision_mode(
        getattr(args, "verdict_decision_mode", "llm")
    )
    hypothesis_verdict_mode = _hypothesis_verdict_mode(
        no_verdict,
        no_grounded_verdict,
        requested_metrics_policy,
    )
    factor_label_lag = int(dataset_cfg.get("dilation", 1))
    if factor_label_lag < 0:
        raise ValueError(
            "TASK PROTOCOL CONFIG.dataset.dilation must be non-negative "
            "for FactorBase label alignment."
        )
    train_df, inference_df, y_raw, w_raw = read_init_data(
        x_path,
        y_path,
        w_path,
        search_range,
        evaluate_range,
        index_path,
        dataset_config=dataset_cfg,
        cache_dir=os.path.join(output_dir, "factor_base", "input_cache"),
        read_cache=resume_requested,
        write_cache=True,
    )
    factorbase_config = _build_factorbase_config(
        args=args,
        output_dir=output_dir,
        train_df=train_df,
        inference_df=inference_df,
        y=_ensure_series(y_raw),
        w=_ensure_series(w_raw),
        factor_label_lag=factor_label_lag,
    )
    factorbase_config["llm"] = llm
    needs_metric_library = (
        bool(getattr(args, "transition_tree_enable", True))
        and not no_verdict
        and not no_grounded_verdict
        and requested_metrics_policy != "never"
        and int(getattr(args, "n_metrics", 0)) > 0
    )
    skill_library = None
    if needs_metric_library:
        market_pool = _infer_metric_market_pool(x_path, index_path)
        skill_library = SkillLibrary(
            manage_path=os.path.join(output_dir, "skill_library") if args.metric_library_manage_path is None else args.metric_library_manage_path,
            base_registry_path=args.metric_library_base_registry_path,
            llm=llm,
            market_pool=market_pool,
            embedding_model=args.metric_library_embedding_model,
            embedding_provider=args.metric_library_embedding_provider,
            embedding_api_key=args.metric_library_embedding_api_key,
            embedding_base_url=args.metric_library_embedding_base_url,
            embedding_api_version=args.metric_library_embedding_api_version,
            metric_eval_timeout_seconds=args.metric_library_metric_eval_timeout_seconds,
            metric_debugger_timeout_seconds=args.metric_library_metric_debugger_timeout_seconds,
            metric_debugger_max_attempts=args.metric_library_metric_debugger_max_attempts,
        )
    metric_schema_config = {
        "use_w": getattr(args, "metric_schema_use_w", True),
        "min_obs_per_day": getattr(args, "metric_schema_min_obs_per_day", 10),
        "top_frac": getattr(args, "metric_schema_top_frac", 0.1),
        "eps": getattr(args, "metric_schema_eps", 1e-12),
        "alpha_strength_weight": getattr(args, "metric_schema_alpha_strength_weight", 1.0),
        "alpha_purity_weight": getattr(args, "metric_schema_alpha_purity_weight", 1.0),
        "alpha_robustness_weight": getattr(args, "metric_schema_alpha_robustness_weight", 0.2),
        "alpha_generalization_weight": getattr(args, "metric_schema_alpha_generalization_weight", 0.05),
    }
    if resume_requested:
        initial_state = _load_root_state_for_resume(
            output_dir=output_dir,
            state_cls=state_cls,
            llm=llm,
            protocol_config=protocol_config,
            metric_schema_config=metric_schema_config,
            default_code_path=args.code_path,
            default_config_path=args.config_path,
        )
        if initial_state is None:
            raise ValueError(
                "resume=True requires an existing root state under "
                f"{os.path.join(output_dir, 'states', 'root')}"
            )
        if not _state_has_fit_outputs(initial_state):
            raise ValueError(
                "resume=True requires existing root fit CSV outputs under "
                f"{os.path.join(output_dir, 'states', 'root', 'fit')}"
            )
    else:

        initial_state = initialize_initial_state(
            args=args,
            output_dir=output_dir,
            factorbase_config=factorbase_config,
            llm=llm,
            protocol_config=protocol_config,
            metric_schema_config=metric_schema_config,
        )

    # Preserve the restored root's reference protocol when resuming a run.
    map_elite_common_split_names = get_search_common_split_names(initial_state.protocol_config)
    manifest = {
        "output_dir": output_dir,
        "output_selection": "best_state",
        "config_path": args.config_path,
        "code_path": args.code_path,
        "initial_config_overrides": copy.deepcopy(
            getattr(args, "initial_config_overrides", None)
        ),
        "effective_initial_config_path": initial_state.config_path,
        "effective_initial_code_path": initial_state.code_path,
        "state_class": state_cls.__name__,
        "tree_class": tree_cls_selected.__name__,
        "input_config_yaml_path": getattr(args, "input_config_yaml_path", None),
        "model": args.model,
        "llm": {
            "provider": provider,
            "resolved_model": resolved_model,
            "credential_source": credential_source,
            "preflight_path": os.path.basename(preflight_path),
            "preflight_status": "passed",
        },
        "use_wandb": bool(getattr(args, "use_wandb", False)),
        "max_iterations": args.max_iterations,
        "transition_tree_enable": bool(getattr(args, "transition_tree_enable", True)),
        "resume": resume_requested,
        "hypothesis_verdict_mode": hypothesis_verdict_mode,
        "verdict_decision_mode": verdict_decision_mode,
        "requested_metrics_policy": requested_metrics_policy,
        "no_verdict": no_verdict,
        "no_veridict": no_verdict,
        "no_grounded_verdict": no_grounded_verdict,
        "llm_verdict": no_grounded_verdict,
        "whether_count_token": whether_count_token,
        "metric_library_enabled": needs_metric_library,
        "token_usage_dir": "token_usage" if whether_count_token else None,
        "token_budget": {
            "search_stop_tokens": search_stop_tokens,
            "checkpoints": token_checkpoints,
            "checkpoint_semantics": "first_completed_solution_at_or_above_budget",
        },
        "n_metrics": args.n_metrics,
        "factor_generation": {
            "min_factors": min_factors,
            "max_factors": max_factors,
        },
        "pending_solution_threshold": args.pending_solution_threshold,
        "reasoning_history_limit": args.reasoning_history_limit,
        "map_elite": {
            "sample_k": args.map_elite_sample_k,
            "sample_frontier_k": args.sample_frontier_k,
            "behavior_dimensions": archive.behavior_dimensions,
            "strength_threshold": args.map_strength_threshold,
            "diversity_threshold": args.map_diversity_threshold,
            "w_strength": args.map_w_strength,
            "w_diversity": args.map_w_diversity,
            "temperature": args.map_temperature,
            "sample_with_probability": args.map_sample_with_probability,
            "generalization_edges": args.map_generalization_edges,
            "purity_edges": args.map_purity_edges,
            "robustness_edges": args.map_robustness_edges,
            "best_state_selection": {
                "method": "global_best_archive_fitness",
                "score_type": "fitness",
            },
            "common_validation_early_stop": {
                "enabled": args.common_validation_early_stop,
                "patience": args.common_validation_early_stop_patience,
                "min_delta": args.common_validation_early_stop_min_delta,
                "metric": "strength_score",
            },
        },
        "factorbase": {
            "max_clusters": args.max_clusters,
            "max_factors_per_cluster": args.max_factors_per_cluster,
            "ic_threshold": args.ic_threshold,
            "corr_threshold": args.corr_threshold,
            "factor_label_lag": factorbase_config.get("factor_label_lag"),
        },
        "metric_schema": metric_schema_config,
    }
    if copied_input_config_yaml_path is not None:
        manifest["copied_input_config_yaml_path"] = copied_input_config_yaml_path
    _write_json(os.path.join(output_dir, "manifest.json"), manifest)
    copied_config_path = _copy_yaml_to_output(args.config_path, output_dir)
    if copied_config_path is not None:
        manifest["copied_config_path"] = copied_config_path
        _write_json(os.path.join(output_dir, "manifest.json"), manifest)
    wandb_tracker = _WandbTracker(
        enabled=bool(getattr(args, "use_wandb", False)),
        output_dir=output_dir,
        manifest=manifest,
        experiment_config=protocol_config,
    )


    state_registry: Dict[str, PredictionState] = {}
    state_registry[initial_state.state_id] = initial_state
    start_iteration = 1
    last_completed_iteration = 0
    resume_snapshot_path = None
    if resume_requested:
        completed_iterations = _completed_iteration_numbers(output_dir)
        last_completed_iteration = completed_iterations[-1] if completed_iterations else 0
        snapshot, resume_snapshot_path = _load_resume_snapshot(output_dir, last_completed_iteration)
        if snapshot is not None:
            archive.restore(snapshot)
            restored_registry = _restore_state_registry_from_snapshot(
                snapshot=snapshot,
                state_cls=state_cls,
                llm=llm,
                protocol_config=protocol_config,
                metric_schema_config=metric_schema_config,
                default_code_path=args.code_path,
                default_config_path=args.config_path,
            )
            state_registry.update(restored_registry)
            state_registry[initial_state.state_id] = initial_state
        else:
            _try_add_to_archive(archive, initial_state)
        start_iteration = last_completed_iteration + 1
        iteration_summaries = _load_iteration_summaries(output_dir, last_completed_iteration)
    else:
        _try_add_to_archive(archive, initial_state)
        iteration_summaries: List[Dict[str, Any]] = []
        wandb_tracker.log_state(
            initial_state,
            iteration=0,
            root_state_id=initial_state.state_id,
            source_root_state_id=None,
        )

    root_common_summary = _compute_map_elite_summary_from_common_splits(initial_state)
    if not isinstance(root_common_summary, dict):
        raise RuntimeError("Unable to compute root common-validation metric summary.")
    root_common_strength = root_common_summary.get("alpha_strength_score")
    if root_common_strength is None or not np.isfinite(root_common_strength):
        raise RuntimeError("Root common-validation strength score is unavailable.")
    root_common_strength = float(root_common_strength)

    common_validation_early_stop_state = _new_common_validation_early_stop_state(
        enabled=args.common_validation_early_stop,
        patience=args.common_validation_early_stop_patience,
        min_delta=args.common_validation_early_stop_min_delta,
    )
    for previous_summary in iteration_summaries:
        previous_eval = (
            (previous_summary.get("best_state") or {})
            .get("common_validation_eval")
            or {}
        )
        _update_common_validation_early_stop(
            common_validation_early_stop_state,
            previous_eval.get("strength_score"),
            int(previous_summary.get("iteration", 0)),
        )

    logged_state_ids = set(state_registry.keys()) if resume_requested else {initial_state.state_id}
    resume_status = {
        "resume_requested": resume_requested,
        "last_completed_iteration": last_completed_iteration,
        "next_iteration": start_iteration,
        "max_iterations": int(args.max_iterations),
        "resume_snapshot_path": resume_snapshot_path,
        "archive_size": archive.size,
        "loaded_state_ids": sorted(state_registry.keys()),
        "common_validation_early_stop": copy.deepcopy(
            common_validation_early_stop_state
        ),
    }
    _write_json(os.path.join(output_dir, "resume_state.json"), resume_status)
    manifest["resume_state"] = resume_status
    # A resumed archive retains the fixed diagnostic boundaries of its snapshot.
    for key in (
        "behavior_dimensions", "generalization_edges", "purity_edges",
        "robustness_edges", "strength_threshold",
        "diversity_threshold", "w_strength", "w_diversity",
    ):
        manifest["map_elite"][key] = getattr(archive, key)
    _write_json(os.path.join(output_dir, "manifest.json"), manifest)
    logger.info("Archive after init/resume: %s", archive.summary())
    expansion_memory = StateExpansionMemory(
        os.path.join(output_dir, "search_memory", "state_expansions.json")
    )
    token_checkpoint_summary_path = os.path.join(
        output_dir, "token_checkpoints", "summary.json"
    )
    token_checkpoint_records: List[Dict[str, Any]] = []
    if resume_requested and os.path.isfile(token_checkpoint_summary_path):
        try:
            with open(token_checkpoint_summary_path, "r", encoding="utf-8") as f:
                saved_checkpoint_summary = json.load(f)
            token_checkpoint_records = list(
                saved_checkpoint_summary.get("checkpoints") or []
            )
        except Exception as exc:
            logger.warning("Unable to restore token checkpoint summary: %s", exc)
    completed_token_checkpoints = {
        int(record["token_budget"])
        for record in token_checkpoint_records
        if isinstance(record, dict) and record.get("token_budget") is not None
    }
    checkpoint_candidate_admission: Dict[str, bool] = {}

    def _on_solution_completed(event: Dict[str, Any]) -> None:
        solution = event["solution"]
        candidate = event.get("candidate_state")
        candidate_key = (
            os.path.abspath(candidate.save_path)
            if candidate is not None and getattr(candidate, "save_path", None)
            else ""
        )
        admitted = False
        if (
            candidate is not None
            and getattr(solution, "whether_execute_success", False) is True
        ):
            admitted = _try_add_to_archive(archive, candidate)
            if admitted:
                state_registry[candidate.state_id] = candidate
            checkpoint_candidate_admission[candidate_key] = admitted

        usage_total = (event.get("token_usage") or {}).get("total") or {}
        cumulative_tokens = int(usage_total.get("total_tokens") or 0)
        newly_crossed = [
            budget
            for budget in token_checkpoints
            if budget <= cumulative_tokens and budget not in completed_token_checkpoints
        ]
        if not newly_crossed:
            return

        ledger = expansion_memory.data.get("solution_execution_ledger") or []
        ledger_record = ledger[-1] if ledger else {}
        trigger = {
            "execution_index": ledger_record.get("execution_index"),
            "iteration": int(event["iteration"]),
            "solution_id": solution.solution_id,
            "source_state_id": event["source_state_id"],
            "status": (
                "success"
                if getattr(solution, "whether_execute_success", False) is True
                else "failed"
            ),
            "candidate_state_id": (
                candidate.state_id if candidate is not None else None
            ),
            "candidate_admitted_to_archive": admitted,
            "cumulative_tokens": cumulative_tokens,
        }
        checkpoint_for_same_event: Optional[Dict[str, Any]] = None
        for budget in newly_crossed:
            try:
                if checkpoint_for_same_event is None:
                    checkpoint = _materialize_token_checkpoint(
                        archive=archive,
                        output_dir=output_dir,
                        token_budget=budget,
                        trigger=trigger,
                        common_split_names=map_elite_common_split_names,
                        evaluate_range=evaluate_range,
                        fallback_state=initial_state,
                    )
                    checkpoint_for_same_event = checkpoint
                else:
                    checkpoint = _reuse_token_checkpoint(
                        output_dir=output_dir,
                        token_budget=budget,
                        trigger=trigger,
                        source_checkpoint=checkpoint_for_same_event,
                    )
            except Exception as exc:
                logger.exception(
                    "Token checkpoint output failed at budget %d: %s",
                    budget,
                    exc,
                )
                _write_json(
                    os.path.join(
                        output_dir,
                        "token_checkpoints",
                        str(int(budget)),
                        "checkpoint_error.json",
                    ),
                    {
                        "token_budget": int(budget),
                        "trigger": trigger,
                        "error": str(exc),
                    },
                )
                continue
            completed_token_checkpoints.add(budget)
            token_checkpoint_records.append(checkpoint)
            token_checkpoint_records.sort(key=lambda item: int(item["token_budget"]))
            _write_json(
                token_checkpoint_summary_path,
                {
                    "checkpoint_semantics": (
                        "first_completed_solution_at_or_above_budget"
                    ),
                    "configured_checkpoints": token_checkpoints,
                    "output_selection": "best_state",
                    "checkpoints": token_checkpoint_records,
                },
            )
            logger.info(
                "Token checkpoint %d frozen after solution %s at %d tokens.",
                budget,
                solution.solution_id,
                cumulative_tokens,
            )
    termination_reason = "max_iterations"

    for iteration in range(start_iteration, args.max_iterations + 1):
        iteration_start_tokens = int(
            (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
        )
        if search_stop_tokens and iteration_start_tokens >= search_stop_tokens:
            termination_reason = "token_budget"
            logger.info(
                "Stopping before iteration %d: cumulative tokens %d >= budget %d.",
                iteration,
                iteration_start_tokens,
                search_stop_tokens,
            )
            break

        _sol_types = args.solution_type or []
        if _sol_types:
            _st_key = _sol_types[min(iteration - 1, len(_sol_types) - 1)]
        else:
            _st_key = "M"
        _iter_change_scope = str(_st_key).strip().upper()
        if _iter_change_scope not in {"F", "N", "M"}:
            raise ValueError(
                f"Invalid solution_type {_st_key!r} at iteration {iteration}; expected F, N, or M."
            )

        iteration_dir = os.path.join(output_dir, "iterations", f"iter_{iteration:03d}")
        iteration_states_dir = os.path.join(iteration_dir, "states")
        iteration_trees_dir = os.path.join(iteration_dir, "trees")
        os.makedirs(iteration_states_dir, exist_ok=True)
        os.makedirs(iteration_trees_dir, exist_ok=True)


        sampled_entries = archive.sample(
            k=args.map_elite_sample_k,
            temperature=args.map_temperature,
            sample_frontier_k=args.sample_frontier_k,
            sample_with_probability=args.map_sample_with_probability,
        )
        if not sampled_entries:
            logger.warning("Iteration %d: archive is empty, using initial state.", iteration)
            sampled_entries = []
            frontier = [initial_state]
        else:
            frontier = []
            for entry in sampled_entries:
                ps = state_registry.get(entry.state_id)
                if ps is not None:
                    frontier.append(ps)
                else:
                    logger.warning("Sampled state %s not in registry, skipping.", entry.state_id)
            if not frontier:
                logger.warning(
                    "Iteration %d: sampled archive states were not loadable; using initial state.",
                    iteration,
                )
                frontier = [initial_state]
        logger.info(
            "Iteration %d: sampled %d root states from archive (archive size=%d)",
            iteration, len(frontier), archive.size,
        )

        all_candidates: List[PredictionState] = []
        expanded_roots: List[Dict[str, Any]] = []

        for state in frontier:
            if state.factor_base is None:
                state.factor_base = FactorsBase(**factorbase_config)
                state.factor_base.init_from_batch(state.active_factors or [])

            root_state = _build_resampled_root_state(
                state=state,
                args=args,
                iteration=iteration,
            )
            if root_state.state_id not in logged_state_ids:
                wandb_tracker.log_state(
                    root_state,
                    iteration=iteration,
                    root_state_id=root_state.state_id,
                    source_root_state_id=state.state_id,
                )
                logged_state_ids.add(root_state.state_id)
            tree_dir = os.path.join(iteration_trees_dir, root_state.state_id)
            os.makedirs(tree_dir, exist_ok=True)
            tree_cls = tree_cls_selected
            tree = tree_cls(
                root_state=root_state,
                skill_library=skill_library,
                factorbase_config=factorbase_config,
                llm=llm,
                dir=tree_dir,
                n_metrics=args.n_metrics,
                n_observations=args.n_observations,
                n_hypotheses=args.n_hypotheses,
                n_solutions=args.n_solutions,
                min_factors=min_factors,
                max_factors=max_factors,
                whether_rank=args.whether_rank,
                whether_include_reasoning_in_rank=args.whether_include_reasoning_in_rank,
                ranking_max_retries=args.ranking_max_retries,
                no_verdict=no_verdict,
                no_grounded_verdict=no_grounded_verdict,
                requested_metrics_policy=requested_metrics_policy,
                verdict_decision_mode=verdict_decision_mode,
                max_parallel_threads=args.max_parallel_threads,
                change_scope=_iter_change_scope,
                expansion_memory=expansion_memory,
                source_state_id=state.state_id,
                iteration=iteration,
                pending_solution_threshold=args.pending_solution_threshold,
                reasoning_history_limit=args.reasoning_history_limit,
                merge=getattr(args, "merge", False),
                search_stop_tokens=search_stop_tokens,
                solution_completed_callback=(
                    _on_solution_completed if token_checkpoints else None
                ),
            )
            try:
                candidates = tree.run_subtree_from_state(
                    exp_dir=iteration_states_dir,
                )
            except LLMError as exc:
                _write_json(
                    os.path.join(tree_dir, "llm_failure.json"),
                    {
                        "iteration": iteration,
                        "root_state_id": root_state.state_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "experiment_aborted": True,
                    },
                )
                flush_token_usage_summary()
                raise
            for tree_state_id, tree_state in sorted(tree.state_nodes.items()):
                if tree_state_id in logged_state_ids:
                    continue
                wandb_tracker.log_state(
                    tree_state,
                    iteration=iteration,
                    root_state_id=root_state.state_id,
                    source_root_state_id=state.state_id,
                )
                logged_state_ids.add(tree_state_id)
            all_candidates.extend(candidates)

            tree_summary = {
                "tree_type": tree_cls.__name__,
                "source_root_state": _summarize_state(state),
                "root_state": _summarize_state(root_state),
                "num_candidates": len(candidates),
                "candidate_scores": [
                    {"state_id": candidate.state_id, "score": candidate.score}
                    for candidate in sorted(candidates, key=_state_score, reverse=True)
                ],
                "tree_summary": tree.summarize(),
                "history": tree.dump_history(),
                "diagnostics_path": "diagnostics.json",
            }
            _write_json(
                os.path.join(tree_dir, "diagnostics.json"),
                tree.dump_diagnostics(),
            )
            _write_json(os.path.join(tree_dir, "tree_summary.json"), tree_summary)
            expanded_roots.append(
                {
                    "source_root_state_id": state.state_id,
                    "root_state_id": root_state.state_id,
                    "num_candidates": len(candidates),
                }
            )
            del tree
            gc.collect()
            current_tokens = int(
                (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
            )
            if search_stop_tokens and current_tokens >= search_stop_tokens:
                termination_reason = "token_budget"
                break


        n_admitted = 0
        for candidate in all_candidates:
            if not getattr(candidate, "whether_execute_success", False):
                continue
            candidate_key = os.path.abspath(candidate.save_path)
            if candidate_key in checkpoint_candidate_admission:
                n_admitted += int(checkpoint_candidate_admission[candidate_key])
                continue
            if _try_add_to_archive(archive, candidate):
                state_registry[candidate.state_id] = candidate
                n_admitted += 1
        logger.info(
            "Iteration %d: %d/%d candidates admitted to archive (archive size=%d)",
            iteration, n_admitted, len(all_candidates), archive.size,
        )

        map_snapshot_path = os.path.join(iteration_dir, "map_elite_snapshot.json")
        snapshot = archive.snapshot()
        _write_json(map_snapshot_path, snapshot)
        wandb_tracker.log_map_snapshot(
            iteration=iteration,
            snapshot=snapshot,
            map_snapshot_path=map_snapshot_path,
            n_candidates=len(all_candidates),
            n_admitted=n_admitted,
        )

        best_state_result = _materialize_best_state(
            snapshot=snapshot,
            output_dir=iteration_dir,
            common_split_names=map_elite_common_split_names,
            evaluate_range=evaluate_range,
            fallback_state=initial_state,
        )
        selected_id = best_state_result["state_id"] if best_state_result else None
        elite_entries = [
            entry for entry in archive.get_elite(k=archive.size, score_type="fitness")
            if entry.state_id == selected_id
        ]
        common_validation_eval = (
            best_state_result.get("common_validation_eval") if best_state_result else None
        )

        common_validation_score = (
            common_validation_eval.get("strength_score")
            if isinstance(common_validation_eval, dict)
            else None
        )
        early_stop_improved = _update_common_validation_early_stop(
            common_validation_early_stop_state,
            common_validation_score,
            iteration,
        )
        iteration_summary = {
            "iteration": iteration,
            "output_selection": "best_state",
            "expanded_roots": expanded_roots,
            "num_total_candidates": len(all_candidates),
            "num_admitted_to_archive": n_admitted,
            "archive_size": archive.size,
            "map_elite_snapshot_path": "map_elite_snapshot.json",
            "sampled_roots": [e.state_id for e in sampled_entries],
            "elite_states": [
                {"state_id": e.state_id, "fitness": e.fitness_score,
                 "strength": e.strength_score, "diversity": e.diversity_score}
                for e in elite_entries
            ],
            "root_common_validation_strength": root_common_strength,
            "best_state": best_state_result,
            "common_validation_early_stop": copy.deepcopy(
                common_validation_early_stop_state
            ),
            "token_budget": {
                "search_stop_tokens": search_stop_tokens,
                "cumulative_tokens": int(
                    (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
                ),
                "reached": bool(
                    search_stop_tokens
                    and int(
                        (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
                    ) >= search_stop_tokens
                ),
            },
        }
        if early_stop_improved and best_state_result is not None:
            _write_json(
                os.path.join(output_dir, "best_common_validation_state.json"),
                {"iteration": iteration, **best_state_result},
            )
        logger.info(
            "Iteration %d: best archive state by fitness = %s, common-valid = %s",
            iteration,
            best_state_result.get("state_id") if best_state_result else None,
            common_validation_eval,
        )

        _write_json(os.path.join(iteration_dir, "iteration_summary.json"), iteration_summary)
        iteration_summaries.append(iteration_summary)
        resume_status = {
            "resume_requested": resume_requested,
            "last_completed_iteration": iteration,
            "next_iteration": iteration + 1,
            "max_iterations": int(args.max_iterations),
            "resume_snapshot_path": map_snapshot_path,
            "archive_size": archive.size,
            "loaded_state_ids": sorted(state_registry.keys()),
            "common_validation_early_stop": copy.deepcopy(
                common_validation_early_stop_state
            ),
        }
        _write_json(os.path.join(output_dir, "resume_state.json"), resume_status)


        sampled_ids = {e.state_id for e in sampled_entries}
        elite_ids = {e.state_id for e in elite_entries}
        keep_ids = sampled_ids | elite_ids
        for candidate in all_candidates:
            if candidate.state_id not in keep_ids:
                candidate.__dict__.pop("input_df", None)
                candidate.__dict__.pop("prediction_df", None)
                candidate.__dict__.pop("analysis_data", None)
                if hasattr(candidate, "factor_base") and candidate.factor_base is not None:
                    candidate.factor_base = None

        del all_candidates
        gc.collect()

        if common_validation_early_stop_state["stopped"]:
            termination_reason = "common_validation_early_stop"
            logger.info(
                "Stopping after iteration %d: common-validation output strength "
                "did not improve by %.6f for %d iterations. Best %.6f at iteration %s.",
                iteration,
                common_validation_early_stop_state["min_delta"],
                common_validation_early_stop_state["patience"],
                common_validation_early_stop_state["best_score"],
                common_validation_early_stop_state["best_iteration"],
            )
            break
        if search_stop_tokens and int(
            (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
        ) >= search_stop_tokens:
            termination_reason = "token_budget"
            logger.info(
                "Stopping after iteration %d at a completed-solution boundary: "
                "%d cumulative tokens (budget=%d).",
                iteration,
                int(
                    (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
                ),
                search_stop_tokens,
            )
            break

    experiment_summary = {
        "output_selection": "best_state",
        "resume": resume_requested,
        "resume_state": resume_status,
        "hypothesis_verdict_mode": hypothesis_verdict_mode,
        "verdict_decision_mode": verdict_decision_mode,
        "requested_metrics_policy": requested_metrics_policy,
        "initial_state": _summarize_state(initial_state),
        "num_iterations_completed": len(iteration_summaries),
        "archive_summary": archive.summary(),
        "common_validation_early_stop": common_validation_early_stop_state,
        "termination_reason": termination_reason,
        "token_budget": {
            "search_stop_tokens": search_stop_tokens,
            "checkpoints": token_checkpoints,
            "checkpoint_summary": (
                os.path.relpath(token_checkpoint_summary_path, output_dir)
                if token_checkpoint_records
                else None
            ),
            "cumulative_tokens": int(
                (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
            ),
            "reached": bool(
                search_stop_tokens
                and int(
                    (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
                ) >= search_stop_tokens
            ),
            "solution_execution_ledger": "search_memory/solution_execution_ledger.jsonl",
        },
        "iteration_summaries": iteration_summaries,
    }
    experiment_summary["best_state"] = _materialize_best_state(
        snapshot=archive.snapshot(),
        output_dir=output_dir,
        common_split_names=map_elite_common_split_names,
        evaluate_range=evaluate_range,
        fallback_state=initial_state,
    )
    if whether_count_token:
        token_usage_summary = flush_token_usage_summary()
        experiment_summary["token_usage"] = {
            "events_path": os.path.relpath(
                token_usage_summary.get("events_path"), output_dir
            ) if token_usage_summary.get("events_path") else None,
            "summary_path": os.path.relpath(
                token_usage_summary.get("summary_path"), output_dir
            ) if token_usage_summary.get("summary_path") else None,
            "total": token_usage_summary.get("total", {}),
        }
    _write_json(os.path.join(output_dir, "experiment_summary.json"), experiment_summary)
    wandb_tracker.finish()
    return experiment_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one TransitionTree experiment.")
    parser.add_argument("--output_dir", type=str, default="./outputs/default")
    parser.add_argument(
        "--config_path",
        type=str,
        default=os.path.join(REPO_ROOT, "experiments", "base", "config.yaml"),
    )
    parser.add_argument(
        "--code_path",
        type=str,
        default=os.path.join(REPO_ROOT, "experiments", "base")
    )
    parser.add_argument(
        "--initial_config_overrides",
        type=json.loads,
        default=None,
        help=(
            "JSON mapping merged into a run-local copy of config_path before root execution. "
            "YAML configs may provide this directly under Experiment."
        ),
    )
    parser.add_argument("--resume", type=_bool_arg, default=False)
    parser.add_argument("--max_iterations", type=int, default=8)
    parser.add_argument(
        "--solution_type",
        type=str,
        nargs="*",
        default=None,
        help='Per-iteration solution type list, e.g. F F F M M. '
             'F=factor-only, N=non-factor-only, M=mix. '
             'If shorter than max_iterations, the last value is repeated.',
    )
    parser.add_argument("--max_parallel_threads", type=int, default=4)


    for dimension in ("generalization", "purity", "robustness"):
        parser.add_argument(f"--map_{dimension}_edges", type=float, nargs="*", default=None,
                            help="Explicit bin edges required for the diagnostic MAP archive.")
    parser.add_argument("--map_elite_sample_k", type=int, default=1,
                        help="Number of states to sample from MAP-Elite archive each iteration")
    parser.add_argument(
        "--sample_frontier_k",
        type=int,
        default=2,
        help="After per-cell sampling, cap total roots to this many (random subsample if "
        "len > sample_frontier_k). If None or len <= sample_frontier_k, no extra cap.",
    )
    parser.add_argument("--map_strength_threshold", type=float, default=0.03)
    parser.add_argument("--map_diversity_threshold", type=float, default=-0.70)
    parser.add_argument("--map_w_strength", type=float, default=1.0)
    parser.add_argument("--map_w_diversity", type=float, default=0.05)
    parser.add_argument("--map_temperature", type=float, default=1.0)
    parser.add_argument(
        "--map_sample_with_probability",
        type=_bool_arg,
        default=True,
        help=(
            "If true, sample MAP-Elites roots with softmax probability over fitness. "
            "If false, select top-scoring roots deterministically."
        ),
    )
    parser.add_argument(
        "--common_validation_early_stop",
        type=_bool_arg,
        default=False,
        help="Stop iterations using common-validation strength of the selected best state.",
    )
    parser.add_argument(
        "--common_validation_early_stop_patience",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--common_validation_early_stop_min_delta",
        type=float,
        default=0.0005,
    )
    parser.add_argument(
        "--n_metrics",
        type=int,
        default=2,
        help="Maximum supplemental requested metrics executed per hypothesis.",
    )
    parser.add_argument(
        "--reasoning_history_limit",
        type=int,
        default=20,
        help="Maximum recent observations, hypotheses, and solutions retained per prompt stage.",
    )
    parser.add_argument(
        "--requested_metrics_policy",
        type=str,
        default="schema_first",
        help=(
            "schema_first: judge hypotheses from metric_schema first and only "
            "request extra metrics after an uncertain verdict. always: request "
            "metrics before verdict. never: judge with metric_schema only."
        ),
    )
    parser.add_argument(
        "--verdict_decision_mode",
        type=str,
        default="llm",
        choices=("llm", "criterion_guarded"),
        help=(
            "llm: use the grounded LLM verdict as the decision; "
            "criterion_guarded: code also forces refuted when any criterion "
            "matches refute_if."
        ),
    )
    parser.add_argument("--transition_tree_enable", type=_bool_arg, default=True)
    parser.add_argument("--n_observations", type=int, default=2)
    parser.add_argument("--n_hypotheses", type=int, default=2)
    parser.add_argument(
        "--merge",
        type=_bool_arg,
        default=False,
        help=(
            "Batch hypothesis, requested-metric planning, verdict, and solution "
            "generation into one LLM call per stage. False preserves the legacy flow."
        ),
    )
    parser.add_argument(
        "--n_solutions",
        type=int,
        default=2,
        help="Number of solutions sampled or selected for execution per expanded state.",
    )
    parser.add_argument(
        "--whether_rank",
        type=_bool_arg,
        default=True,
        help="Use an LLM ranking call; false uses uniform random sampling.",
    )
    parser.add_argument(
        "--whether_include_reasoning_in_rank",
        type=_bool_arg,
        default=True,
    )
    parser.add_argument("--ranking_max_retries", type=int, default=5)
    parser.add_argument(
        "--pending_solution_threshold",
        type=int,
        default=2,
        help=(
            "Skip reasoning for a selected MAP state when at least this many "
            "compatible, unexecuted solutions are already available."
        ),
    )
    parser.add_argument("--min_factors", type=int, default=3)
    parser.add_argument("--max_factors", type=int, default=5)
    parser.add_argument("--no_verdict", "--no_veridict", dest="no_verdict", type=_bool_arg, default=False)
    parser.add_argument(
        "--no_grounded_verdict",
        "--llm_verdict",
        "--LLM_Verdict",
        dest="no_grounded_verdict",
        type=_bool_arg,
        default=False,
    )
    parser.add_argument("--max_clusters", type=int, default=100)
    parser.add_argument("--factor_debugger_max_attempts", type=int, default=2)
    parser.add_argument("--factor_debugger_timeout_seconds", type=float, default=300.0)
    parser.add_argument("--max_factors_per_cluster", type=int, default=100)
    parser.add_argument("--ic_threshold", type=float, default=0.01)
    parser.add_argument("--corr_threshold", type=float, default=0.7)
    parser.add_argument("--metric_library_manage_path", type=str, default=None)
    parser.add_argument(
        "--metric_library_base_registry_path",
        type=str,
        default=DEFAULT_METRIC_LIBRARY_BASE_REGISTRY_PATH,
    )
    parser.add_argument("--metric_library_embedding_model", type=str, default="text-embedding-3-large")
    parser.add_argument("--metric_library_embedding_provider", type=str, default=None)
    parser.add_argument("--metric_library_embedding_api_key", type=str, default=None)
    parser.add_argument("--metric_library_embedding_base_url", type=str, default=None)
    parser.add_argument("--metric_library_embedding_api_version", type=str, default=None)
    parser.add_argument("--metric_library_metric_eval_timeout_seconds", type=float, default=60.0)
    parser.add_argument("--metric_library_metric_debugger_timeout_seconds", type=float, default=None)
    parser.add_argument("--metric_library_metric_debugger_max_attempts", type=int, default=5)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--whether_sample_split", action="store_true")
    parser.add_argument("--whether_count_token", type=_bool_arg, default=False)
    parser.add_argument(
        "--search_stop_tokens",
        type=int,
        default=0,
        help=(
            "Stop search after a fully executed solution brings cumulative LLM usage "
            "to or above this threshold; 0 disables the token budget."
        ),
    )
    parser.add_argument(
        "--token_checkpoints",
        type=int,
        nargs="*",
        default=[],
        help=(
            "Token budgets to snapshot immediately after the first completed "
            "solution reaches or exceeds each value."
        ),
    )
    parser.add_argument("--num_variable_splits", type=int, default=0)
    parser.add_argument("--train_year", type=int, default=10)
    parser.add_argument("--valid_year", type=int, default=1)
    parser.add_argument(
        "--min_variable_valid_start_separation_days",
        type=int,
        default=0,
        help=(
            "Minimum calendar-day separation between sampled variable-split "
            "validation start dates."
        ),
    )
    parser.add_argument(
        "--variable_split_sample_date_range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=[20100101, 20171231],
    )
    parser.add_argument(
        "--variable_split_clip_date_range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=[20050101, 20181231],
    )

    parser.add_argument("--model", type=str, default="gpt-4.1")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--reasoning_effort", type=str, default=None)
    parser.add_argument("--max_tokens", type=int, default=12000)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry_delay", type=int, default=5)
    parser.add_argument("--system_message", type=str, default=None)
    parser.add_argument(
        "--llm_provider",
        type=str,
        choices=("openai", "azure", "gemini", "deepseek"),
        default="azure",
        help=(
            "openai: official OpenAI API; set OPENAI_API_KEY or pass --api_key. "
            "azure: Azure OpenAI (--base_url, --api_version). "
            "When using azure, --model should be the Azure deployment name. "
            "gemini: Google Gemini OpenAI-compatible API; set GEMINI_API_KEY or pass --api_key. "
            "deepseek: DeepSeek OpenAI-compatible API; set DEEPSEEK_API_KEY or pass --api_key."
        ),
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=DEFAULT_AZURE_OPENAI_BASE_URL,
    )
    parser.add_argument(
        "--api_version",
        type=str,
        default="2024-12-01-preview",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
    )

    parser.add_argument("--metric_schema_use_w", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=True)
    parser.add_argument("--metric_schema_min_obs_per_day", type=int, default=10)
    parser.add_argument("--metric_schema_top_frac", type=float, default=0.1)
    parser.add_argument("--metric_schema_eps", type=float, default=1e-12)
    parser.add_argument("--metric_schema_alpha_strength_weight", type=float, default=1.0)
    parser.add_argument("--metric_schema_alpha_purity_weight", type=float, default=1.0)
    parser.add_argument("--metric_schema_alpha_robustness_weight", type=float, default=0.2)
    parser.add_argument("--metric_schema_alpha_generalization_weight", type=float, default=0.05)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    summary = run_experiment(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
