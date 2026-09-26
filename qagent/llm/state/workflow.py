from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from qagent.llm.client import LLMResponseFormatError, OpenAILLM
from qagent.llm.prompts.gen_hypo_verdict import (
    gen_joint_verdict,
    gen_joint_verdict_batch,
)
from qagent.llm.prompts.gen_hypothesis import gen_hypothesis, gen_hypotheses_batch
from qagent.llm.prompts.gen_metrics import gen_evidence_plan, gen_evidence_plan_batch
from qagent.llm.prompts.gen_observation import gen_observation
from qagent.llm.prompts.gen_factor import compact_factor_catalog
from qagent.llm.prompts.gen_solution import (
    gen_intervention_plan,
    gen_intervention_plans_batch,
)
from qagent.execution.edit_scope import (
    ChangeScope,
    FACTOR_EDIT_PATH,
    MODEL_EDIT_PATHS,
    allowed_idea_types,
    normalize_change_scope,
    normalize_idea_type,
)
from qagent.llm.state.base import SearchStateBase
from qagent.llm.state.evidence import (
    build_observation_metric_view,
    build_metric_planner_catalog,
    normalize_observation_evidence,
    resolve_schema_evidence,
    validate_factual_premises,
)
from qagent.llm.state.experiment_snapshot import build_experiment_snapshot
from qagent.data.pit import pit_prompt_context
from qagent.llm.state.models import (
    Hypothesis,
    Observation,
    RequestedMetricSpec,
    Solution,
)
from qagent.metrics.skill_library import SkillLibrary


def _hypothesis_payload(hypothesis: Hypothesis) -> Dict[str, Any]:
    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "claim": hypothesis.claim,
        "mechanism": hypothesis.mechanism,
        "hypothesis_type": hypothesis.hypothesis_type,
        "factual_premises": hypothesis.factual_premises,
        "diagnostic_criteria": hypothesis.diagnostic_criteria,
    }


def _observation_payload(observation: Observation) -> Dict[str, Any]:
    metadata = observation.metadata or {}
    return {
        "observation_id": observation.observation_id,
        "pattern": observation.description,
        "severity": metadata.get("severity"),
        "scope": metadata.get("scope"),
        "category": metadata.get("category") or [],
        "evidence": metadata.get("evidence") or [],
    }


def _solution_hypothesis_payload(hypothesis: Hypothesis) -> Dict[str, Any]:
    return {
        **_hypothesis_payload(hypothesis),
        "support_status": hypothesis.support_status,
        "evidence_bundle": hypothesis.evidence_bundle,
        "verdict_details": hypothesis.verdict_details,
    }


def _previous_solution_payload(
    prior_reasoning_history: Optional[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:

    previous_solutions: List[Dict[str, Any]] = []
    if isinstance(prior_reasoning_history, dict):
        attempts = prior_reasoning_history.get("prior_attempts_on_current_state") or []
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            solution = attempt.get("solution") or {}
            outcome = attempt.get("outcome") or {}
            if not isinstance(solution, dict) or not isinstance(outcome, dict):
                continue
            previous_solutions.append(
                {
                    "type": solution.get("type"),
                    "intervention": solution.get("intervention"),
                    "outcome": {"status": outcome.get("status")},
                }
            )
    return {"previous_solutions_on_current_state": previous_solutions}


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _read_current_config(state: SearchStateBase) -> Dict[str, Any]:
    candidate_config_path = os.path.join(state.code_path, "config.yaml")
    fallback_config_path = getattr(state, "config_path", "")
    config_path = candidate_config_path if os.path.exists(candidate_config_path) else fallback_config_path
    if not config_path or not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    return payload if isinstance(payload, dict) else {}


def _read_current_factor_context(state: SearchStateBase) -> Dict[str, Any]:
    registered_factors = compact_factor_catalog(
        getattr(state, "active_factors", None) or []
    )
    factor_base = getattr(state, "factor_base", None)
    raw_df = getattr(factor_base, "raw_df", None)
    available_columns = (
        [str(column) for column in raw_df.columns]
        if raw_df is not None and hasattr(raw_df, "columns")
        else []
    )
    return {
        "registered_factors": registered_factors,
        "evolution_surface": (
            "factor_base"
            if factor_base is not None
            else "factor.py"
        ),
        "available_columns": available_columns,
        "forbidden_factor_inputs": ["label/target y", "sample weight w", "future data"],
    }


def _target_name(target: Dict[str, Any]) -> Any:
    columns = [str(column) for column in target.get("columns") or []]
    if target.get("beta_adjusted"):
        return "beta_adjusted_return"
    if len(columns) == 1:
        return columns[0]
    return columns


def _model_config_context(config: Dict[str, Any]) -> Dict[str, Any]:
    trainer = config.get("trainer") if isinstance(config.get("trainer"), dict) else {}
    return {
        "backend": config.get("backend"),
        "model": config.get("model") if isinstance(config.get("model"), dict) else {},
        "trainer": {
            key: value
            for key, value in trainer.items()
            if key != "outdir"
        },
    }


def _build_solution_prompt_context(
    state: SearchStateBase,
    change_scope: object,
    factor_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    scope = normalize_change_scope(change_scope)
    snapshot = build_experiment_snapshot(state)
    target = snapshot.get("target") if isinstance(snapshot.get("target"), dict) else {}
    timing = (
        snapshot.get("temporal_input")
        if isinstance(snapshot.get("temporal_input"), dict)
        else {}
    )
    common_context: Dict[str, Any] = {
        "market": snapshot.get("market"),
        "frequency": snapshot.get("frequency"),
        "target": _target_name(target),
        "target_horizon_days": target.get("horizon_days"),
        "lookback_window": timing.get("lookback_window"),
    }
    universe_context = snapshot.get("universe")
    if isinstance(universe_context, dict) and universe_context:
        common_context["universe"] = universe_context
    if timing.get("dilation") is not None:
        common_context["dilation"] = timing["dilation"]

    generated_factor_names = list(
        (snapshot.get("features") or {}).get("generated_factors") or []
    )
    if scope is ChangeScope.MODEL_ONLY:
        return {
            **common_context,
            **_model_config_context(_read_current_config(state)),
            "active_factor_names": generated_factor_names,
        }

    factor_context = factor_context or _read_current_factor_context(state)
    registered_factors = list(factor_context.get("registered_factors") or [])
    if not registered_factors:
        registered_factors = [{"name": name} for name in generated_factor_names]
    active_factor_names = [
        str(item.get("name"))
        for item in registered_factors
        if isinstance(item, dict) and item.get("name")
    ]
    available_columns = list(factor_context.get("available_columns") or [])
    if not available_columns:
        available_columns = list(
            (snapshot.get("features") or {}).get("base_inputs") or []
        )

    factor_prompt_context = {
        "evolution_surface": factor_context.get("evolution_surface"),
        "available_columns": available_columns,
        "active_factors": registered_factors,
        "point_in_time_constraints": [
            "Use only current and past feature values.",
            "Apply time-series operations independently per stock.",
            "Do not use labels, sample weights, negative shifts, centered windows, or backward filling.",
        ],
    }
    if isinstance(universe_context, dict) and universe_context:
        factor_prompt_context["universe"] = universe_context
        factor_prompt_context["point_in_time_constraints"].extend(
            [
                "Treat each date's existing rows as that date's complete eligible universe.",
                "Never reindex to a global stock list or synthesize rows for absent securities.",
                "Compute cross-sectional transforms only across rows present on that date.",
            ]
        )
    if scope is ChangeScope.FACTOR_ONLY:
        return {**common_context, **factor_prompt_context}
    model_prompt_context = {
        **_model_config_context(_read_current_config(state)),
        "active_factor_names": active_factor_names,
    }
    return {
        **common_context,
        "factor_context": factor_prompt_context,
        "model_context": model_prompt_context,
    }


def _normalize_edit_target(value: Any) -> str:
    text = str(value or "").strip()
    allowed = set(MODEL_EDIT_PATHS) | {FACTOR_EDIT_PATH, "factor_base"}
    for target in sorted(allowed, key=len, reverse=True):
        if text == target:
            return target
        if text.startswith(target):
            suffix = text[len(target):]
            if suffix.startswith((" ", "(", "[", ":", "#")):
                return target
    return text


def _mixed_intervention_section(
    raw_plan: Dict[str, Any],
    section_name: str,
    *,
    require_target_components: bool,
) -> Dict[str, Any]:
    section = raw_plan.get(section_name)
    if not isinstance(section, dict):
        raise LLMResponseFormatError(
            f"Mixed intervention must contain an object named `{section_name}`."
        )
    normalized = {
        "summary": str(section.get("summary", "")).strip(),
        "mechanism": str(section.get("mechanism", "")).strip(),
        "change_set": _string_list(section.get("change_set")),
        "target_components": [
            _normalize_edit_target(value)
            for value in _string_list(section.get("target_components"))
        ],
        "expected_metric_effects": _string_list(
            section.get("expected_metric_effects")
        ),
        "implementation_notes": _string_list(section.get("implementation_notes")),
        "success_criteria": _string_list(section.get("success_criteria")),
    }
    required = [
        "summary",
        "mechanism",
        "change_set",
        "expected_metric_effects",
        "implementation_notes",
        "success_criteria",
    ]
    if require_target_components:
        required.append("target_components")
    missing = [name for name in required if not normalized[name]]
    if missing:
        raise LLMResponseFormatError(
            f"Mixed `{section_name}` is missing required fields: "
            + ", ".join(missing)
        )
    return normalized


def _validate_solution_target_components(
    solution_type: str,
    target_components: List[str],
    *,
    factor_surface: str = FACTOR_EDIT_PATH,
) -> None:
    targets = set(target_components)
    allowed_targets = set(MODEL_EDIT_PATHS) | {factor_surface}
    unknown_targets = targets - allowed_targets
    if unknown_targets:
        raise LLMResponseFormatError(
            "Solution targets files outside the editable experiment surface: "
            + ", ".join(sorted(unknown_targets))
        )
    if solution_type == "factor" and targets != {factor_surface}:
        raise LLMResponseFormatError(
            f"Factor solution must target {factor_surface} and no model/config components."
        )
    if solution_type == "model" and factor_surface in targets:
        raise LLMResponseFormatError(
            f"Model solution must not target {factor_surface}."
        )
    if solution_type == "mixed":
        if factor_surface not in targets or not targets.intersection(MODEL_EDIT_PATHS):
            raise LLMResponseFormatError(
                f"Mixed solution must target {factor_surface} and at least one model/config component."
            )


def _format_requested_metric_results(
    metric_results: List[Dict[str, Any]],
) -> List[RequestedMetricSpec]:
    formatted_metrics = []
    for metric in metric_results:
        formatted_metrics.append(
            RequestedMetricSpec(
                name=metric.get("name"),
                split=metric.get("split"),
                date_range=metric.get("date_range"),
                universe=metric.get("universe"),
                description=metric.get("description"),
                tag=metric.get("tags") or metric.get("tag"),
                expectation=metric.get("expectation"),
                value=metric.get("value"),
                error=metric.get("error"),
                columns=metric.get("columns", []),
                skill_id=metric.get("skill_id"),
                hypothesis_id=metric.get("hypothesis_id"),
                criterion_id=metric.get("criterion_id"),
            )
        )
    return formatted_metrics


def _requested_metric_specs_payload(metrics: List[RequestedMetricSpec]) -> List[Any]:
    payload: List[Any] = []
    for metric in metrics or []:
        if is_dataclass(metric):
            payload.append(asdict(metric))
        elif isinstance(metric, dict):
            payload.append(metric)
        else:
            payload.append(str(metric))
    return payload


def generate_observations_fn(
    state: SearchStateBase,
    llm: OpenAILLM,
    previous_observations: Optional[List[Observation]] = None,
    n_observations: int = 5,
    prior_reasoning_history: Optional[Dict[str, Any]] = None,
) -> List[Observation]:
    basic_metrics = state.get_metric_schema()
    observation_metric_view = build_observation_metric_view(basic_metrics)
    experiment_snapshot = build_experiment_snapshot(state, metric_schema=basic_metrics)
    previous_observations_payload = [
        obs.description if hasattr(obs, "description") else str(obs)
        for obs in (previous_observations or [])
    ]
    raw_observations = gen_observation(
        observation_metric_view,
        previous_observations=previous_observations_payload,
        llm=llm,
        n_observations=n_observations,
        experiment_snapshot=experiment_snapshot,
        prior_reasoning_history=prior_reasoning_history,
    )
    if not isinstance(raw_observations, list):
        raise LLMResponseFormatError("Observation generation did not return a JSON list.")

    observations: List[Observation] = []
    for idx, item in enumerate(raw_observations):
        if isinstance(item, dict):
            description = str(item.get("pattern", "")).strip()
            metadata = dict(item)
            metadata["evidence"] = normalize_observation_evidence(
                item.get("evidence"), basic_metrics
            )
        elif isinstance(item, str):
            description = item.strip()
            metadata = {}
        else:
            continue
        if not description:
            continue
        obs_id = f"O_{state.state_id}_{idx + 1:03d}"
        observations.append(
            Observation(
                observation_id=obs_id,
                state_id=state.state_id,
                description=description,
                metadata=metadata,
            )
        )
    if n_observations > 0 and not observations:
        raise LLMResponseFormatError(
            "Observation generation returned no valid observations; the tree was not advanced."
        )
    return observations


def generate_hypotheses_fn(
    state: SearchStateBase,
    obs: Observation,
    llm: OpenAILLM,
    n_hypotheses: int = 3,
    prior_reasoning_history: Optional[Dict[str, Any]] = None,
) -> List[Hypothesis]:
    experiment_snapshot = build_experiment_snapshot(state)
    raw_hypotheses = gen_hypothesis(
        experiment_snapshot=experiment_snapshot,
        observation=_observation_payload(obs),
        llm=llm,
        n_hypotheses=n_hypotheses,
        prior_reasoning_history=prior_reasoning_history,
    )
    if not isinstance(raw_hypotheses, list):
        raise LLMResponseFormatError("Hypothesis generation did not return a JSON list.")

    hypotheses: List[Hypothesis] = []
    for idx, item in enumerate(raw_hypotheses):
        if not isinstance(item, dict):
            continue
        hyp_id = f"H_{obs.observation_id}_{idx + 1:03d}"
        hypotheses.append(
            Hypothesis(
                hypothesis_id=hyp_id,
                observation_id=obs.observation_id,
                claim=str(item.get("claim", "")).strip(),
                mechanism=str(item.get("mechanism", "")).strip(),
                hypothesis_type=str(item.get("hypothesis_type", "other")).strip(),
                factual_premises=list(item.get("factual_premises") or []),
                diagnostic_criteria=list(item.get("diagnostic_criteria") or []),
            )
        )
    if n_hypotheses > 0 and not hypotheses:
        raise LLMResponseFormatError(
            f"Hypothesis generation returned no valid hypotheses for {obs.observation_id}."
        )
    return hypotheses


def generate_hypotheses_batch_fn(
    state: SearchStateBase,
    observations: List[Observation],
    llm: OpenAILLM,
    n_hypotheses: int = 3,
    prior_reasoning_history: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Hypothesis]]:

    if not observations:
        return {}
    try:
        raw_by_observation = gen_hypotheses_batch(
            experiment_snapshot=build_experiment_snapshot(state),
            observations=[_observation_payload(obs) for obs in observations],
            llm=llm,
            n_hypotheses=n_hypotheses,
            prior_reasoning_history=prior_reasoning_history,
        )
    except LLMResponseFormatError:
        raw_by_observation = {}
    hypotheses_by_observation: Dict[str, List[Hypothesis]] = {}
    for obs in observations:
        raw_hypotheses = raw_by_observation.get(obs.observation_id, [])
        if not raw_hypotheses:
            hypotheses_by_observation[obs.observation_id] = generate_hypotheses_fn(
                state,
                obs,
                llm,
                n_hypotheses=n_hypotheses,
                prior_reasoning_history=prior_reasoning_history,
            )
            continue
        hypotheses_by_observation[obs.observation_id] = [
            Hypothesis(
                hypothesis_id=f"H_{obs.observation_id}_{idx + 1:03d}",
                observation_id=obs.observation_id,
                claim=str(item.get("claim", "")).strip(),
                mechanism=str(item.get("mechanism", "")).strip(),
                hypothesis_type=str(item.get("hypothesis_type", "other")).strip(),
                factual_premises=list(item.get("factual_premises") or []),
                diagnostic_criteria=list(item.get("diagnostic_criteria") or []),
            )
            for idx, item in enumerate(raw_hypotheses)
        ]
    return hypotheses_by_observation


def _criterion_id(criterion: Dict[str, Any], index: int) -> str:
    return str(criterion.get("criterion_id") or f"C{index}").strip()


def _refresh_evidence_bundle(hypothesis: Hypothesis) -> None:
    supplemental_by_criterion: Dict[str, List[Dict[str, Any]]] = {}
    for index, metric in enumerate(_requested_metric_specs_payload(hypothesis.requested_metrics), start=1):
        if not isinstance(metric, dict):
            continue
        criterion_id = str(metric.get("criterion_id") or "").strip()
        evidence = {
            "evidence_id": (
                f"requested:{hypothesis.hypothesis_id}:{criterion_id}:"
                f"{metric.get('skill_id') or metric.get('name')}:{index}"
            ),
            "source": "requested_metric",
            "criterion_id": criterion_id,
            "skill_id": metric.get("skill_id"),
            "name": metric.get("name"),
            "split": metric.get("split"),
            "date_range": metric.get("date_range"),
            "expectation": metric.get("expectation"),
            "value": metric.get("value"),
            "error": metric.get("error"),
        }
        supplemental_by_criterion.setdefault(criterion_id, []).append(evidence)

    criteria_payload = []
    for criterion_plan in hypothesis.evidence_plan.get("criteria", []):
        criterion_id = criterion_plan["criterion_id"]
        supplemental = supplemental_by_criterion.get(criterion_id, [])
        usable_supplemental = any(
            (item.get("error") is None or item.get("error") == "")
            and item.get("value") is not None
            for item in supplemental
        )
        schema_evidence = criterion_plan.get("schema_evidence", [])
        criteria_payload.append(
            {
                "criterion_id": criterion_id,
                "test": criterion_plan.get("test"),
                "support_if": criterion_plan.get("support_if"),
                "refute_if": criterion_plan.get("refute_if"),
                "coverage": "covered" if schema_evidence or usable_supplemental else "missing",
                "schema_evidence": schema_evidence,
                "supplemental_evidence": supplemental,
            }
        )
    hypothesis.evidence_bundle = {
        "hypothesis_id": hypothesis.hypothesis_id,
        "factual_premise_results": hypothesis.factual_premise_results,
        "criteria": criteria_payload,
    }


def prepare_hypothesis_evidence_fn(
    state: SearchStateBase,
    obs: Observation,
    hyp: Hypothesis,
) -> Dict[str, Any]:
    metric_schema = state.get_metric_schema()
    observation_payload = _observation_payload(obs)
    observation_metric_paths = {
        item.get("metric_path")
        for item in observation_payload.get("evidence", [])
        if isinstance(item, dict) and item.get("metric_path")
    }
    experiment_snapshot = build_experiment_snapshot(state, metric_schema=metric_schema)
    hyp.factual_premise_results = validate_factual_premises(
        hyp.factual_premises,
        experiment_snapshot=experiment_snapshot,
        observation=observation_payload,
        metric_schema=metric_schema,
    )
    for item in hyp.factual_premise_results:
        item["evidence_id"] = (
            f"premise:{hyp.hypothesis_id}:{item.get('premise_id')}"
        )

    criteria_plan = []
    for index, criterion in enumerate(hyp.diagnostic_criteria, start=1):
        criterion_id = _criterion_id(criterion, index)
        criterion["criterion_id"] = criterion_id
        refs = criterion.get("existing_evidence_refs")
        refs = refs if isinstance(refs, list) else []
        refs = [ref for ref in refs if ref in observation_metric_paths]
        schema_evidence = resolve_schema_evidence(metric_schema, refs)
        criteria_plan.append(
            {
                "criterion_id": criterion_id,
                "test": criterion.get("test"),
                "support_if": criterion.get("support_if"),
                "refute_if": criterion.get("refute_if"),
                "schema_metric_paths": [item["metric_path"] for item in schema_evidence],
                "schema_evidence": schema_evidence,
            }
        )

    premise_refuted = any(
        item.get("status") == "refuted" for item in hyp.factual_premise_results
    )
    hyp.evidence_plan = {
        "criteria": criteria_plan,
        "requires_metric_planning": (
            not premise_refuted
            and any(not item["schema_evidence"] for item in criteria_plan)
        ),
    }
    hyp.requested_metrics = []
    _refresh_evidence_bundle(hyp)
    return hyp.evidence_bundle


def _available_analysis_columns(analysis_data: Dict[str, Any]) -> List[str]:
    columns: List[str] = []
    seen = set()
    for df in analysis_data.values():
        if not isinstance(df, pd.DataFrame):
            continue
        for column in df.columns.tolist():
            if column not in seen:
                seen.add(column)
                columns.append(column)
    return columns


def _configured_metric_range(split_config: Dict[str, Any]) -> Optional[List[int]]:
    for key in ("valid_range", "test_range", "train_range"):
        value = split_config.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return [int(value[0]), int(value[1])]
    return None


def _range_is_configured(date_range: List[int], split_config: Dict[str, Any]) -> bool:
    configured_ranges = [
        value
        for value in split_config.values()
        if isinstance(value, (list, tuple)) and len(value) == 2
    ]
    return any(
        date_range[0] >= int(configured[0])
        and date_range[1] <= int(configured[1])
        for configured in configured_ranges
    )


def _resolve_metric_scopes(
    metric: Dict[str, Any],
    date_ranges: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], Optional[str]]:
    raw_splits = metric.get("split")
    splits = [raw_splits] if isinstance(raw_splits, str) else raw_splits
    if not isinstance(splits, list) or not splits:
        return [], "split must contain at least one configured split"
    splits = list(dict.fromkeys(str(split) for split in splits))
    if any(split not in date_ranges for split in splits):
        return [], f"unknown split in {splits}; configured splits are {sorted(date_ranges)}"

    raw_ranges = metric.get("date_range")
    if raw_ranges in (None, []):
        scopes = []
        for split in splits:
            default_range = _configured_metric_range(date_ranges[split])
            if default_range is None:
                return [], f"split {split} has no configured train/valid/test range"
            scopes.append(
                {**metric, "split": [split], "date_range": [default_range]}
            )
        return scopes, None
    if (
        isinstance(raw_ranges, list)
        and len(raw_ranges) == 2
        and not isinstance(raw_ranges[0], (list, tuple))
    ):
        raw_ranges = [raw_ranges]
    if not isinstance(raw_ranges, list) or not raw_ranges:
        return [], "date_range must contain one or more [start, end] ranges"

    normalized_ranges = []
    for date_range in raw_ranges:
        if not isinstance(date_range, (list, tuple)) or len(date_range) != 2:
            return [], f"invalid date range {date_range!r}"
        try:
            normalized = [int(date_range[0]), int(date_range[1])]
        except (TypeError, ValueError):
            return [], f"non-integer date range {date_range!r}"
        if normalized[0] > normalized[1]:
            return [], f"date range starts after it ends: {normalized}"
        normalized_ranges.append(normalized)

    if len(splits) == 1:
        split = splits[0]
        if not all(
            _range_is_configured(date_range, date_ranges[split])
            for date_range in normalized_ranges
        ):
            return [], f"date_range escapes configured ranges for {split}"
        return [
            {**metric, "split": [split], "date_range": normalized_ranges}
        ], None

    scopes = []
    if len(normalized_ranges) == len(splits):
        pairs = zip(splits, normalized_ranges)
    else:
        pairs = (
            (split, date_range)
            for split in splits
            for date_range in normalized_ranges
            if _range_is_configured(date_range, date_ranges[split])
        )
    for split, date_range in pairs:
        if not _range_is_configured(date_range, date_ranges[split]):
            return [], f"date_range {date_range} escapes configured ranges for {split}"
        scopes.append(
            {**metric, "split": [split], "date_range": [date_range]}
        )
    if not scopes:
        return [], "no split/date_range pair matches the configured experiment scopes"
    return scopes, None


def _sanitize_metric_scope(
    metric: Dict[str, Any],
    date_ranges: Dict[str, Any],
) -> Optional[Dict[str, Any]]:

    scopes, _ = _resolve_metric_scopes(metric, date_ranges)
    return scopes[0] if scopes else None


def generate_requested_metrics_fn(
    state: SearchStateBase,
    obs: Observation,
    hypotheses: List[Hypothesis],
    llm: OpenAILLM,
    skill_library: SkillLibrary,
    date_ranges: Dict[str, Any],
    n_metrics: int = 3,
    force_plan: bool = False,
) -> Dict[str, List[RequestedMetricSpec]]:

    return _generate_requested_metrics_for_groups(
        state=state,
        observation_hypotheses=[(obs, hypotheses)],
        llm=llm,
        skill_library=skill_library,
        date_ranges=date_ranges,
        n_metrics=n_metrics,
        force_plan=force_plan,
        merge=False,
    )


def generate_requested_metrics_batch_fn(
    state: SearchStateBase,
    observation_hypotheses: List[tuple[Observation, List[Hypothesis]]],
    llm: OpenAILLM,
    skill_library: SkillLibrary,
    date_ranges: Dict[str, Any],
    n_metrics: int = 3,
    force_plan: bool = False,
) -> Dict[str, List[RequestedMetricSpec]]:

    return _generate_requested_metrics_for_groups(
        state=state,
        observation_hypotheses=observation_hypotheses,
        llm=llm,
        skill_library=skill_library,
        date_ranges=date_ranges,
        n_metrics=n_metrics,
        force_plan=force_plan,
        merge=True,
    )


def _generate_requested_metrics_for_groups(
    state: SearchStateBase,
    observation_hypotheses: List[tuple[Observation, List[Hypothesis]]],
    llm: OpenAILLM,
    skill_library: SkillLibrary,
    date_ranges: Dict[str, Any],
    n_metrics: int,
    force_plan: bool,
    merge: bool,
) -> Dict[str, List[RequestedMetricSpec]]:
    hypotheses = [
        hypothesis
        for _, grouped_hypotheses in observation_hypotheses
        for hypothesis in grouped_hypotheses
    ]
    observation_by_hypothesis = {
        hypothesis.hypothesis_id: obs
        for obs, grouped_hypotheses in observation_hypotheses
        for hypothesis in grouped_hypotheses
    }
    for hypothesis in hypotheses:
        prepare_hypothesis_evidence_fn(
            state,
            observation_by_hypothesis[hypothesis.hypothesis_id],
            hypothesis,
        )

    planning_payload = []
    valid_criteria = set()
    for hypothesis in hypotheses:
        if any(
            item.get("status") == "refuted"
            for item in hypothesis.factual_premise_results
        ):
            continue
        target_criteria = []
        for criterion in hypothesis.evidence_plan.get("criteria", []):
            if force_plan or not criterion.get("schema_evidence"):
                target_criteria.append(
                    {
                        "criterion_id": criterion["criterion_id"],
                        "test": criterion.get("test"),
                        "support_if": criterion.get("support_if"),
                        "refute_if": criterion.get("refute_if"),
                    }
                )
                valid_criteria.add((hypothesis.hypothesis_id, criterion["criterion_id"]))
        if target_criteria:
            item = {
                "hypothesis_id": hypothesis.hypothesis_id,
                "claim": hypothesis.claim,
                "mechanism": hypothesis.mechanism,
                "diagnostic_criteria": target_criteria,
            }
            if merge:
                item["observation_id"] = hypothesis.observation_id
            planning_payload.append(item)

    if not planning_payload or n_metrics <= 0:
        return {hypothesis.hypothesis_id: [] for hypothesis in hypotheses}

    metric_schema = state.get_metric_schema()
    analysis_data = state.get_analysis_data()
    available_columns = _available_analysis_columns(analysis_data)
    skill_catalog = skill_library.catalog()
    skill_ids = {item["skill_id"] for item in skill_catalog}
    schema_catalog = build_metric_planner_catalog(metric_schema)
    catalog_paths = {item["metric_path"] for item in schema_catalog}
    execution_context = {
        "available_columns": available_columns,
        "available_splits_and_ranges": date_ranges,
        "available_universe": skill_library.market_pool,
    }
    universe_contract = pit_prompt_context(
        ((getattr(state, "protocol_config", None) or {}).get("dataset") or {})
    )
    if universe_contract:
        execution_context["universe_contract"] = universe_contract
        execution_context["row_eligibility"] = (
            "Row presence defines dated universe membership; w defines label validity, not membership."
        )
    if merge:
        planned_observation_ids = {
            item["observation_id"] for item in planning_payload
        }
        try:
            plan = gen_evidence_plan_batch(
                observations=[
                    _observation_payload(obs)
                    for obs, _ in observation_hypotheses
                    if obs.observation_id in planned_observation_ids
                ],
                hypotheses=planning_payload,
                schema_catalog=schema_catalog,
                skill_catalog=skill_catalog,
                execution_context=execution_context,
                n_metrics=n_metrics,
                llm=llm,
            )
        except LLMResponseFormatError:
            return _generate_requested_metrics_individually(
                state,
                observation_hypotheses,
                llm,
                skill_library,
                date_ranges,
                n_metrics,
                force_plan,
            )
    else:
        plan = gen_evidence_plan(
            observation=_observation_payload(observation_hypotheses[0][0]),
            hypotheses=planning_payload,
            schema_catalog=schema_catalog,
            skill_catalog=skill_catalog,
            execution_context=execution_context,
            n_metrics=n_metrics,
            llm=llm,
        )
    if not plan.get("criterion_plans"):
        if merge:
            return _generate_requested_metrics_individually(
                state,
                observation_hypotheses,
                llm,
                skill_library,
                date_ranges,
                n_metrics,
                force_plan,
            )
        raise LLMResponseFormatError(
            "Metric planning returned no valid criterion plans for unresolved evidence."
        )

    hypothesis_by_id = {hypothesis.hypothesis_id: hypothesis for hypothesis in hypotheses}
    metric_requests: List[Dict[str, Any]] = []
    supplemental_metric_counts = {
        hypothesis.hypothesis_id: 0 for hypothesis in hypotheses
    }
    accepted_plans: List[Dict[str, Any]] = []
    rejections_by_hypothesis: Dict[str, List[Dict[str, Any]]] = {
        hypothesis.hypothesis_id: [] for hypothesis in hypotheses
    }
    for criterion_plan in plan.get("criterion_plans", []):
        key = (
            str(criterion_plan.get("hypothesis_id", "")),
            str(criterion_plan.get("criterion_id", "")),
        )
        if key not in valid_criteria:
            continue
        hypothesis = hypothesis_by_id[key[0]]
        target = next(
            item
            for item in hypothesis.evidence_plan["criteria"]
            if item["criterion_id"] == key[1]
        )
        schema_evidence = resolve_schema_evidence(
            metric_schema,
            [
                path
                for path in criterion_plan.get("schema_metric_paths", [])
                if path in catalog_paths
            ],
        )
        known_paths = {item["metric_path"] for item in target["schema_evidence"]}
        for item in schema_evidence:
            if item["metric_path"] not in known_paths:
                target["schema_evidence"].append(item)
                target["schema_metric_paths"].append(item["metric_path"])
        accepted_plans.append(criterion_plan)

        for metric in criterion_plan.get("supplemental_metrics", []):
            if supplemental_metric_counts[key[0]] >= n_metrics:
                break
            if not isinstance(metric, dict):
                continue
            scoped_metrics, scope_error = _resolve_metric_scopes(metric, date_ranges)
            if not scoped_metrics:
                rejections_by_hypothesis[key[0]].append(
                    {
                        "criterion_id": key[1],
                        "metric_name": metric.get("name"),
                        "reason": scope_error or "invalid metric execution scope",
                    }
                )
                continue
            skill_id = metric.get("skill_id")
            if skill_id is not None and skill_id not in skill_ids:
                rejections_by_hypothesis[key[0]].append(
                    {
                        "criterion_id": key[1],
                        "metric_name": metric.get("name"),
                        "reason": f"unknown skill_id {skill_id!r}",
                    }
                )
                continue
            requested_columns = metric.get("columns")
            if not isinstance(requested_columns, list):
                rejections_by_hypothesis[key[0]].append(
                    {
                        "criterion_id": key[1],
                        "metric_name": metric.get("name"),
                        "reason": "columns must be a list",
                    }
                )
                continue
            columns = [column for column in requested_columns if column in available_columns]
            if not columns and skill_id is None:
                rejections_by_hypothesis[key[0]].append(
                    {
                        "criterion_id": key[1],
                        "metric_name": metric.get("name"),
                        "reason": "no requested columns exist in analysis data",
                    }
                )
                continue
            for scoped_metric in scoped_metrics:
                metric_requests.append(
                    {
                        **scoped_metric,
                        "skill_id": skill_id,
                        "columns": columns,
                        "universe": skill_library.market_pool,
                        "hypothesis_id": key[0],
                        "criterion_id": key[1],
                    }
                )
            supplemental_metric_counts[key[0]] += 1

    if not accepted_plans:
        if merge:
            return _generate_requested_metrics_individually(
                state,
                observation_hypotheses,
                llm,
                skill_library,
                date_ranges,
                n_metrics,
                force_plan,
            )
        raise LLMResponseFormatError(
            "Metric planning returned no criterion plan matching the requested hypotheses."
        )

    for hypothesis in hypotheses:
        hypothesis.evidence_plan["metric_planner_output"] = [
            item
            for item in accepted_plans
            if item.get("hypothesis_id") == hypothesis.hypothesis_id
        ]
        hypothesis.evidence_plan["metric_planner_rejections"] = (
            rejections_by_hypothesis[hypothesis.hypothesis_id]
        )

    metric_results = skill_library.query(metric_requests, analysis_data) if metric_requests else []
    formatted = _format_requested_metric_results(metric_results)
    results_by_hypothesis: Dict[str, List[RequestedMetricSpec]] = {
        hypothesis.hypothesis_id: [] for hypothesis in hypotheses
    }
    for metric in formatted:
        if metric.hypothesis_id in results_by_hypothesis:
            results_by_hypothesis[metric.hypothesis_id].append(metric)
    for hypothesis in hypotheses:
        hypothesis.requested_metrics = results_by_hypothesis[hypothesis.hypothesis_id]
        _refresh_evidence_bundle(hypothesis)
    return results_by_hypothesis


def _generate_requested_metrics_individually(
    state: SearchStateBase,
    observation_hypotheses: List[tuple[Observation, List[Hypothesis]]],
    llm: OpenAILLM,
    skill_library: SkillLibrary,
    date_ranges: Dict[str, Any],
    n_metrics: int,
    force_plan: bool,
) -> Dict[str, List[RequestedMetricSpec]]:
    results: Dict[str, List[RequestedMetricSpec]] = {}
    for obs, hypotheses in observation_hypotheses:
        results.update(
            generate_requested_metrics_fn(
                state,
                obs,
                hypotheses,
                llm,
                skill_library=skill_library,
                date_ranges=date_ranges,
                n_metrics=n_metrics,
                force_plan=force_plan,
            )
        )
    return results


def generate_solution_fn(
    state: SearchStateBase,
    obs: Observation,
    hyp: Hypothesis,
    llm: OpenAILLM,
    change_scope: object = "M",
    prior_reasoning_history: Optional[Dict[str, Any]] = None,
) -> Optional[Solution]:
    normalized_scope = normalize_change_scope(change_scope)
    factor_surface = (
        "factor_base" if getattr(state, "factor_base", None) is not None else FACTOR_EDIT_PATH
    )
    current_factor_context = (
        None
        if normalized_scope is ChangeScope.MODEL_ONLY
        else _read_current_factor_context(state)
    )
    solution_context = _build_solution_prompt_context(
        state,
        normalized_scope,
        factor_context=current_factor_context,
    )
    raw_plan = gen_intervention_plan(
        _observation_payload(obs),
        _solution_hypothesis_payload(hyp),
        solution_context=solution_context,
        llm=llm,
        change_scope=normalized_scope,
        previous_solutions=_previous_solution_payload(prior_reasoning_history),
    )
    if not isinstance(raw_plan, dict):
        raise LLMResponseFormatError("Intervention generation did not return a JSON object.")

    return _solution_from_raw_plan(
        hyp,
        raw_plan,
        normalized_scope=normalized_scope,
        factor_surface=factor_surface,
    )


def _solution_from_raw_plan(
    hyp: Hypothesis,
    raw_plan: Dict[str, Any],
    *,
    normalized_scope: ChangeScope,
    factor_surface: str,
) -> Optional[Solution]:


    status = str(raw_plan.get("status", "")).strip().lower()
    if status == "abstain":
        reason = str(raw_plan.get("abstain_reason", "")).strip()
        hyp.utility_status = "abstained"
        hyp.status = "exhausted"
        hyp.verdict_details["intervention_abstention"] = reason or (
            "No credible intervention was proposed under the current change scope."
        )
        return None
    if status != "propose":
        raise LLMResponseFormatError(
            "Intervention status must be either 'propose' or 'abstain'."
        )

    raw_type = normalize_idea_type(raw_plan.get("type"))
    if raw_type not in allowed_idea_types(normalized_scope):
        raise LLMResponseFormatError(
            f"Solution type {raw_type!r} violates iteration change scope {normalized_scope.value}."
        )

    description = str(raw_plan.get("intervention_summary", "")).strip()
    mechanism = str(raw_plan.get("mechanism", "")).strip()
    scope_rationale = str(
        raw_plan.get("coupling_rationale") or raw_plan.get("scope_rationale") or ""
    ).strip()
    factor_intervention: Dict[str, Any] = {}
    model_intervention: Dict[str, Any] = {}
    if raw_type == "mixed":
        factor_intervention = _mixed_intervention_section(
            raw_plan,
            "factor_intervention",
            require_target_components=False,
        )
        model_intervention = _mixed_intervention_section(
            raw_plan,
            "model_intervention",
            require_target_components=True,
        )
        invalid_model_targets = set(model_intervention["target_components"]) - set(
            MODEL_EDIT_PATHS
        )
        if invalid_model_targets:
            raise LLMResponseFormatError(
                "Mixed model intervention targets non-model components: "
                + ", ".join(sorted(invalid_model_targets))
            )
        factor_intervention["evolution_surface"] = factor_surface
        change_set = list(factor_intervention["change_set"]) + list(
            model_intervention["change_set"]
        )
        target_components = [factor_surface] + list(
            model_intervention["target_components"]
        )
    else:
        change_set = _string_list(raw_plan.get("change_set"))
        target_components = [
            _normalize_edit_target(value)
            for value in _string_list(raw_plan.get("target_components"))
        ]
        if raw_type == "factor":
            target_components = [
                factor_surface
                if target in {FACTOR_EDIT_PATH, "factor_base"}
                else target
                for target in target_components
            ]
    expected_metric_effects = _string_list(raw_plan.get("expected_metric_effects"))
    implementation_notes = _string_list(raw_plan.get("implementation_notes"))
    success_criteria = _string_list(raw_plan.get("success_criteria"))
    missing_fields = [
        name
        for name, value in (
            ("intervention_summary", description),
            ("mechanism", mechanism),
            ("scope_rationale", scope_rationale),
            ("change_set", change_set),
            ("target_components", target_components),
            ("expected_metric_effects", expected_metric_effects),
            ("success_criteria", success_criteria),
        )
        if not value
    ]
    if missing_fields:
        raise LLMResponseFormatError(
            "Proposed intervention is missing required fields: "
            + ", ".join(missing_fields)
        )
    if raw_type != "mixed":
        _validate_solution_target_components(
            raw_type,
            target_components,
            factor_surface=factor_surface,
        )

    hyp.utility_status = "actionable"
    return Solution(
        solution_id=f"S_{hyp.hypothesis_id}_001",
        hypothesis_id=hyp.hypothesis_id,
        solution_type=raw_type,
        change_scope=normalized_scope.value,
        description=description,
        mechanism=mechanism,
        scope_rationale=scope_rationale,
        change_set=change_set,
        factor_intervention=factor_intervention,
        model_intervention=model_intervention,
        target_components=target_components,
        expected_metric_effects=expected_metric_effects,
        implementation_notes=implementation_notes,
        success_criteria=success_criteria,
        validation_checks=success_criteria,
    )


def generate_solutions_batch_fn(
    state: SearchStateBase,
    diagnosis_tasks: List[tuple[Observation, Hypothesis]],
    llm: OpenAILLM,
    change_scope: object = "M",
    prior_reasoning_history: Optional[Dict[str, Any]] = None,
) -> Dict[str, Optional[Solution]]:





    if not diagnosis_tasks:
        return {}
    normalized_scope = normalize_change_scope(change_scope)
    factor_surface = (
        "factor_base" if getattr(state, "factor_base", None) is not None else FACTOR_EDIT_PATH
    )
    current_factor_context = (
        None
        if normalized_scope is ChangeScope.MODEL_ONLY
        else _read_current_factor_context(state)
    )
    solution_context = _build_solution_prompt_context(
        state,
        normalized_scope,
        factor_context=current_factor_context,
    )
    prompt_tasks = [
        {
            "hypothesis_id": hyp.hypothesis_id,
            "observation": _observation_payload(obs),
            "diagnosis_hypothesis": _solution_hypothesis_payload(hyp),
        }
        for obs, hyp in diagnosis_tasks
    ]
    try:
        raw_plans = gen_intervention_plans_batch(
            diagnosis_tasks=prompt_tasks,
            solution_context=solution_context,
            llm=llm,
            change_scope=normalized_scope,
            previous_solutions=_previous_solution_payload(prior_reasoning_history),
        )
    except LLMResponseFormatError:
        raw_plans = {}

    solutions: Dict[str, Optional[Solution]] = {}
    for obs, hyp in diagnosis_tasks:
        raw_plan = raw_plans.get(hyp.hypothesis_id)
        if raw_plan is not None:
            try:
                solutions[hyp.hypothesis_id] = _solution_from_raw_plan(
                    hyp,
                    raw_plan,
                    normalized_scope=normalized_scope,
                    factor_surface=factor_surface,
                )
                continue
            except LLMResponseFormatError:
                pass
        solutions[hyp.hypothesis_id] = generate_solution_fn(
            state,
            obs,
            hyp,
            llm,
            change_scope=normalized_scope,
            prior_reasoning_history=prior_reasoning_history,
        )
    return solutions


def _normalize_support_status(raw_status: Optional[str]) -> str:
    status = (raw_status or "").strip().lower()
    if status in {"confirmed", "support", "supported"}:
        return "supported"
    if status in {"rejected", "refuted"}:
        return "refuted"
    return "uncertain"


def _normalize_criterion_evaluation(item: Dict[str, Any]) -> tuple[str, str]:

    condition_match = str(
        item.get("condition_match") or item.get("matched_condition") or ""
    ).strip().lower()
    if condition_match in {"support_if", "support", "supports", "supported"}:
        return "supports", "support_if"
    if condition_match in {"refute_if", "refute", "refutes", "refuted"}:
        return "refutes", "refute_if"
    if condition_match in {"neither", "unresolved", "uncertain"}:
        return "unresolved", "neither"


    raw_status = str(item.get("status") or "").strip().lower()
    if raw_status in {"support", "supports", "supported"}:
        return "supports", "support_if"
    if raw_status in {"refute", "refutes", "refuted"}:
        return "refutes", "refute_if"
    return "unresolved", "neither"


def _evidence_is_usable(evidence: Dict[str, Any]) -> bool:
    return (
        (evidence.get("error") is None or evidence.get("error") == "")
        and evidence.get("value") is not None
    )


def normalize_verdict_decision_mode(mode: str) -> str:
    normalized = str(mode or "llm").strip().lower().replace("-", "_")
    aliases = {
        "default": "llm",
        "model": "llm",
        "code": "criterion_guarded",
        "guarded": "criterion_guarded",
        "rule_guarded": "criterion_guarded",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"llm", "criterion_guarded"}:
        raise ValueError(
            "verdict_decision_mode must be one of {'llm', 'criterion_guarded'}."
        )
    return normalized


def verdict_hypotheses_fn(
    state: SearchStateBase,
    obs: Observation,
    hypotheses: List[Hypothesis],
    llm: Optional[OpenAILLM] = None,
    decision_mode: str = "llm",
) -> Dict[str, str]:
    if not hypotheses:
        return {}
    decision_mode = normalize_verdict_decision_mode(decision_mode)
    for hypothesis in hypotheses:
        if not hypothesis.evidence_bundle:
            prepare_hypothesis_evidence_fn(state, obs, hypothesis)

    llm_obj = llm if llm is not None else getattr(state, "llm", None)
    response = gen_joint_verdict(
        observation=_observation_payload(obs),
        hypotheses=[_hypothesis_payload(hypothesis) for hypothesis in hypotheses],
        evidence_bundles=[hypothesis.evidence_bundle for hypothesis in hypotheses],
        llm=llm_obj,
    )
    return _apply_joint_verdict_response(
        hypotheses,
        response,
        decision_mode=decision_mode,
    )


def _apply_joint_verdict_response(
    hypotheses: List[Hypothesis],
    response: Dict[str, Any],
    *,
    decision_mode: str,
) -> Dict[str, str]:

    verdict_by_id = {
        str(item.get("hypothesis_id")): item
        for item in response.get("verdicts", [])
        if isinstance(item, dict)
    }
    missing_verdicts = {
        hypothesis.hypothesis_id for hypothesis in hypotheses
    } - set(verdict_by_id)
    if missing_verdicts:
        raise LLMResponseFormatError(
            "Joint verdict omitted hypotheses: " + ", ".join(sorted(missing_verdicts))
        )

    statuses: Dict[str, str] = {}
    for hypothesis in hypotheses:
        verdict = verdict_by_id.get(hypothesis.hypothesis_id, {})
        llm_status = _normalize_support_status(verdict.get("verdict"))
        premise_refuted = any(
            item.get("status") == "refuted"
            for item in hypothesis.factual_premise_results
        )
        premise_unresolved = any(
            item.get("status") == "unresolved"
            for item in hypothesis.factual_premise_results
        )
        criterion_missing = any(
            item.get("coverage") != "covered"
            for item in hypothesis.evidence_bundle.get("criteria", [])
        )
        llm_reason = str(verdict.get("reason", "")).strip()

        evidence_by_criterion: Dict[str, Dict[str, Dict[str, Any]]] = {}
        required_criteria: List[str] = []
        for criterion in hypothesis.evidence_bundle.get("criteria", []):
            criterion_id = str(criterion.get("criterion_id") or "").strip()
            if not criterion_id:
                continue
            required_criteria.append(criterion_id)
            evidence_by_criterion[criterion_id] = {
                str(item.get("evidence_id")): item
                for group in ("schema_evidence", "supplemental_evidence")
                for item in criterion.get(group, [])
                if item.get("evidence_id")
            }

        raw_evaluations = {
            str(item.get("criterion_id")): item
            for item in verdict.get("criteria_evaluation", [])
            if isinstance(item, dict)
            and str(item.get("criterion_id") or "") in evidence_by_criterion
        }
        criteria_evaluation = []
        for criterion_id in required_criteria:
            item = raw_evaluations.get(criterion_id)
            if item is None:
                criteria_evaluation.append(
                    {
                        "criterion_id": criterion_id,
                        "condition_match": "neither",
                        "status": "unresolved",
                        "evidence_refs": [],
                        "observed_result": "",
                        "reason": "The verdict response omitted this diagnostic criterion.",
                    }
                )
                continue

            criterion_evidence = evidence_by_criterion[criterion_id]
            raw_refs = item.get("evidence_refs", [])
            raw_refs = raw_refs if isinstance(raw_refs, list) else []
            evidence_refs = [ref for ref in raw_refs if ref in criterion_evidence]
            status, condition_match = _normalize_criterion_evaluation(item)
            usable_refs = [
                ref
                for ref in evidence_refs
                if _evidence_is_usable(criterion_evidence[ref])
            ]
            reason = str(item.get("reason") or "").strip()
            if status in {"supports", "refutes"} and not usable_refs:
                status = "unresolved"
                condition_match = "neither"
                reason = (
                    "The claimed condition match has no usable evidence reference. "
                    + reason
                ).strip()
            criteria_evaluation.append(
                {
                    **item,
                    "criterion_id": criterion_id,
                    "condition_match": condition_match,
                    "status": status,
                    "evidence_refs": evidence_refs,
                    "reason": reason,
                }
            )

        refuting_criteria = [
            item["criterion_id"]
            for item in criteria_evaluation
            if item.get("status") == "refutes"
        ]
        all_criteria_support = bool(required_criteria) and all(
            item.get("status") == "supports"
            for item in criteria_evaluation
        )
        can_support = (
            llm_status == "supported"
            and all_criteria_support
            and not premise_unresolved
            and not premise_refuted
            and not criterion_missing
        )
        grounded_refutation = premise_refuted or bool(refuting_criteria)

        if decision_mode == "criterion_guarded" and grounded_refutation:
            status = "refuted"
            if premise_refuted:
                reason = (
                    "At least one machine-checked factual premise is false. "
                    + llm_reason
                )
            else:
                reason = (
                    "Diagnostic criteria matched refute_if: "
                    + ", ".join(refuting_criteria)
                    + ". "
                    + llm_reason
                )
        elif llm_status == "refuted" and grounded_refutation:
            status = "refuted"
            reason = llm_reason
        elif can_support:
            status = "supported"
            reason = llm_reason
        else:
            status = "uncertain"
            reason = llm_reason
            if llm_status == "supported":
                reason = (
                    "The LLM's supported verdict lacked complete grounded supporting "
                    "criteria. " + reason
                )
            elif llm_status == "refuted" and not grounded_refutation:
                reason = (
                    "The LLM's refuted verdict lacked a grounded refuting premise or "
                    "criterion. " + reason
                )
        hypothesis.support_status = status
        hypothesis.reasoning = reason
        hypothesis.verdict_details = {
            "hypothesis_id": hypothesis.hypothesis_id,
            "verdict": status,
            "llm_verdict": llm_status,
            "decision_mode": decision_mode,
            "falsification_summary": verdict.get("falsification_summary"),
            "criteria_evaluation": criteria_evaluation,
            "reason": reason,
        }
        statuses[hypothesis.hypothesis_id] = status
    return statuses


def verdict_hypotheses_batch_fn(
    state: SearchStateBase,
    observation_hypotheses: List[tuple[Observation, List[Hypothesis]]],
    llm: Optional[OpenAILLM] = None,
    decision_mode: str = "llm",
) -> Dict[str, str]:

    hypotheses = [
        hypothesis
        for _, grouped_hypotheses in observation_hypotheses
        for hypothesis in grouped_hypotheses
    ]
    if not hypotheses:
        return {}
    decision_mode = normalize_verdict_decision_mode(decision_mode)
    for obs, grouped_hypotheses in observation_hypotheses:
        for hypothesis in grouped_hypotheses:
            if not hypothesis.evidence_bundle:
                prepare_hypothesis_evidence_fn(state, obs, hypothesis)

    llm_obj = llm if llm is not None else getattr(state, "llm", None)
    try:
        response = gen_joint_verdict_batch(
            observations=[_observation_payload(obs) for obs, _ in observation_hypotheses],
            hypotheses=[
                {**_hypothesis_payload(hypothesis), "observation_id": hypothesis.observation_id}
                for hypothesis in hypotheses
            ],
            evidence_bundles=[hypothesis.evidence_bundle for hypothesis in hypotheses],
            llm=llm_obj,
        )
    except LLMResponseFormatError:
        response = {"verdicts": []}
    returned_ids = {
        str(item.get("hypothesis_id"))
        for item in response.get("verdicts", [])
        if isinstance(item, dict)
    }
    available = [
        hypothesis for hypothesis in hypotheses if hypothesis.hypothesis_id in returned_ids
    ]
    statuses = (
        _apply_joint_verdict_response(
            available,
            response,
            decision_mode=decision_mode,
        )
        if available
        else {}
    )
    for obs, grouped_hypotheses in observation_hypotheses:
        missing = [
            hypothesis
            for hypothesis in grouped_hypotheses
            if hypothesis.hypothesis_id not in returned_ids
        ]
        if missing:
            statuses.update(
                verdict_hypotheses_fn(
                    state,
                    obs,
                    missing,
                    llm=llm_obj,
                    decision_mode=decision_mode,
                )
            )
    return statuses
