from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from dash.core.runner import build_parser, run_experiment
from dash.execution.sandbox import configure_docker

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_YAML = REPO_ROOT / "config.yaml"
DEFAULT_EXPERIMENT_CONFIG_PATH = REPO_ROOT / "experiments" / "base" / "config.yaml"


def _take(section: Dict[str, Any], *keys: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in keys:
        if k in section:
            out[k] = section[k]
    return out


def flatten_run_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:

    if not raw:
        return {}
    retired = {
        "version", "RuleBase", "rule_base", "whether_use_rule_base",
        "rule_base_sigma", "rule_base_eta", "rule_base_num_rule_thres",
        "sigma", "eta", "eat", "num_rule_thres", "penalty_s", "penalty_h", "top_k",
        "ensemble_enabled", "ensemble_k", "ensemble_score_type",
        "elite_strength_score_threshold",
        "map_bin_mode", "map_strength_edges", "map_diversity_edges",
    }
    removed_paths = []
    for section_name, section in (
        ("", raw),
        ("Experiment", raw.get("Experiment") or {}),
        ("TransitionTree", raw.get("TransitionTree") or {}),
        ("FactorBase", raw.get("FactorBase") or {}),
        ("MAPElite", raw.get("MAPElite") or {}),
    ):
        removed_paths.extend(
            f"{section_name}.{key}" if section_name else key
            for key in sorted(retired.intersection(section))
        )
    if removed_paths:
        raise ValueError(
            "Removed DASH configuration options: " + ", ".join(removed_paths)
            + ". Delete these fields; DASH uses FactorBase search, three diagnostic MAP axes, "
            "and selects one state by archive fitness."
        )
    out: Dict[str, Any] = {}

    exp = raw.get("Experiment") or {}
    out.update(
        _take(
            exp,
            "output_dir",
            "config_path",
            "code_path",
            "resume",
            "max_iterations",
            "use_wandb",
            "whether_count_token",
            "max_parallel_threads",
            "solution_type",
            "initial_config_overrides",
        )
    )

    llm = raw.get("LLM") or {}
    out.update(
        _take(
            llm,
            "model",
            "temperature",
            "top_p",
            "reasoning_effort",
            "max_tokens",
            "timeout",
            "retries",
            "retry_delay",
            "base_url",
            "api_version",
            "whether_count_token",
        )
    )
    if "system_message" in llm:
        out["system_message"] = llm["system_message"]
    if "provider" in llm and llm["provider"] is not None:
        out["llm_provider"] = llm["provider"]
    if "api_key" in llm and llm["api_key"] is not None:
        out["api_key"] = llm["api_key"]

    fb = raw.get("FactorBase") or {}
    out.update(
        _take(
            fb,
            "max_clusters",
            "max_factors_per_cluster",
            "ic_threshold",
            "corr_threshold",
            "factor_debugger_max_attempts",
            "factor_debugger_timeout_seconds",
        )
    )

    tt = raw.get("TransitionTree") or {}
    if "enable" in tt:
        out["transition_tree_enable"] = bool(tt["enable"])
    out.update(
        _take(
            tt,
            "n_metrics",
            "n_observations",
            "n_hypotheses",
            "n_solutions",
            "merge",
            "whether_rank",
            "whether_include_reasoning_in_rank",
            "ranking_max_retries",
            "pending_solution_threshold",
            "reasoning_history_limit",
            "min_factors",
            "max_factors",
            "requested_metrics_policy",
            "verdict_decision_mode",
        )
    )
    if "n_factors" in tt and "max_factors" not in tt:

        legacy_max = int(tt["n_factors"])
        out["max_factors"] = legacy_max
        out.setdefault("min_factors", min(5, legacy_max))
    if "no_verdict" in tt:
        out["no_verdict"] = bool(tt["no_verdict"])
    if "no_veridict" in tt:
        out["no_verdict"] = bool(tt["no_veridict"])
    if "no_grounded_verdict" in tt:
        out["no_grounded_verdict"] = bool(tt["no_grounded_verdict"])
    if "LLM_Verdict" in tt:
        out["no_grounded_verdict"] = bool(tt["LLM_Verdict"])
    if "llm_verdict" in tt:
        out["no_grounded_verdict"] = bool(tt["llm_verdict"])

    ms = raw.get("Metric_Schema") or {}
    for ms_key in (
        "use_w", "min_obs_per_day", "top_frac", "eps",
        "alpha_strength_weight", "alpha_purity_weight",
        "alpha_robustness_weight", "alpha_generalization_weight",
    ):
        if ms_key in ms:
            out[f"metric_schema_{ms_key}"] = ms[ms_key]

    mp = raw.get("MAPElite") or {}
    out.update(
        _take(
            mp,
            "map_elite_sample_k",
            "sample_frontier_k",
            "map_strength_threshold",
            "map_diversity_threshold",
            "map_w_strength",
            "map_w_diversity",
            "map_temperature",
            "map_sample_with_probability",
            "map_generalization_edges",
            "map_purity_edges",
            "map_robustness_edges",
            "common_validation_early_stop",
            "common_validation_early_stop_patience",
            "common_validation_early_stop_min_delta",
        )
    )

    metric_library = raw.get("MetricLibrary") or {}
    if "manage_path" in metric_library:
        out["metric_library_manage_path"] = metric_library["manage_path"]
    if "base_registry_path" in metric_library:
        out["metric_library_base_registry_path"] = metric_library["base_registry_path"]
    if "embedding_model" in metric_library:
        out["metric_library_embedding_model"] = metric_library["embedding_model"]
    if "embedding_provider" in metric_library:
        out["metric_library_embedding_provider"] = metric_library["embedding_provider"]
    if "embedding_api_key" in metric_library:
        out["metric_library_embedding_api_key"] = metric_library["embedding_api_key"]
    if "embedding_base_url" in metric_library:
        out["metric_library_embedding_base_url"] = metric_library["embedding_base_url"]
    if "embedding_api_version" in metric_library:
        out["metric_library_embedding_api_version"] = metric_library["embedding_api_version"]
    if "metric_eval_timeout_seconds" in metric_library:
        out["metric_library_metric_eval_timeout_seconds"] = metric_library["metric_eval_timeout_seconds"]
    if "metric_debugger_timeout_seconds" in metric_library:
        out["metric_library_metric_debugger_timeout_seconds"] = metric_library["metric_debugger_timeout_seconds"]
    if "metric_debugger_max_attempts" in metric_library:
        out["metric_library_metric_debugger_max_attempts"] = metric_library["metric_debugger_max_attempts"]
    if "whether_sample_split" in raw:
        out["whether_sample_split"] = bool(raw["whether_sample_split"])
    if "whether_count_token" in raw:
        out["whether_count_token"] = bool(raw["whether_count_token"])
    token_budget = raw.get("TokenBudget") or {}
    if "search_stop_tokens" in token_budget:
        out["search_stop_tokens"] = token_budget["search_stop_tokens"]
    if "checkpoints" in token_budget:
        out["token_checkpoints"] = token_budget["checkpoints"]
    variable_split_cfg = raw.get("Variable Split Config") or {}
    if "num_variable_splits" in variable_split_cfg:
        out["num_variable_splits"] = variable_split_cfg["num_variable_splits"]
    if "train_year" in variable_split_cfg:
        out["train_year"] = variable_split_cfg["train_year"]
    if "valid_year" in variable_split_cfg:
        out["valid_year"] = variable_split_cfg["valid_year"]
    if "min_variable_valid_start_separation_days" in variable_split_cfg:
        out["min_variable_valid_start_separation_days"] = variable_split_cfg[
            "min_variable_valid_start_separation_days"
        ]
    if "sample_date_range" in variable_split_cfg:
        out["variable_split_sample_date_range"] = variable_split_cfg["sample_date_range"]
    if "clip_date_range" in variable_split_cfg:
        out["variable_split_clip_date_range"] = variable_split_cfg["clip_date_range"]

    return out


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _normalize_protocol_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    protocol = dict(raw or {})
    dataset_cfg = protocol.get("dataset")
    if isinstance(dataset_cfg, dict) and "dataset" in dataset_cfg and len(dataset_cfg) == 1:
        nested = dataset_cfg.get("dataset")
        if isinstance(nested, dict):
            protocol["dataset"] = nested
            dataset_cfg = nested
    if isinstance(dataset_cfg, dict) and "inference_range" in dataset_cfg and "evaluate_range" not in dataset_cfg:
        dataset_cfg["evaluate_range"] = dataset_cfg.pop("inference_range")
    return protocol


def main() -> None:
    argv = list(sys.argv[1:])
    defaults_path = DEFAULT_CONFIG_YAML
    if argv and not argv[0].startswith("-"):
        defaults_path = Path(argv[0]).expanduser().resolve()
        argv = argv[1:]

    with open(defaults_path, "r", encoding="utf-8") as f:
        raw_yaml_text = f.read()
    raw_config = load_yaml(defaults_path)
    configure_docker(raw_config.get("Docker"))
    flat = flatten_run_config(raw_config)
    flat.setdefault("config_path", str(DEFAULT_EXPERIMENT_CONFIG_PATH))
    parser = build_parser()
    parser.set_defaults(**flat)
    args = parser.parse_args(argv)
    args.protocol_config = _normalize_protocol_config(raw_config.get("TASK PROTOCOL CONFIG"))
    args.input_config_yaml_path = str(defaults_path)
    args.input_config_yaml_content = raw_yaml_text
    summary = run_experiment(args)


if __name__ == "__main__":
    main()
