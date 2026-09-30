from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RequestedMetricSpec:


    name: str
    split: str
    date_range: List[int]
    universe: List[str]
    description: str
    tag: List[str]
    expectation: Any
    value: Any
    error: Any = None
    columns: List[str] = field(default_factory=list)
    skill_id: Optional[str] = None
    hypothesis_id: Optional[str] = None
    criterion_id: Optional[str] = None


def metric_specs_to_prompt(metrics: list) -> str:
    metric_dicts = [asdict(metric) for metric in metrics]
    return json.dumps(metric_dicts, ensure_ascii=False, indent=2, default=str)


def metric_schema_to_prompt(metric_schema: Dict[str, Any]) -> str:
    return json.dumps(metric_schema, ensure_ascii=False, indent=2, default=str)


@dataclass
class ReasoningStep:


    from_state_id: str
    observation_id: str
    hypothesis_id: str
    solution_id: str
    to_state_id: Optional[str] = None


@dataclass
class Solution:


    solution_id: str
    hypothesis_id: str
    solution_type: str = "factor"
    change_scope: str = "M"
    description: str = ""
    mechanism: str = ""
    scope_rationale: str = ""
    change_set: List[str] = field(default_factory=list)
    factor_intervention: Dict[str, Any] = field(default_factory=dict)
    model_intervention: Dict[str, Any] = field(default_factory=dict)
    target_components: List[str] = field(default_factory=list)
    expected_metric_effects: List[str] = field(default_factory=list)
    implementation_notes: List[str] = field(default_factory=list)
    success_criteria: List[str] = field(default_factory=list)
    validation_checks: List[str] = field(default_factory=list)
    promise_score: float = 0.0
    rank_score: float = 0.0
    status: str = "pending"
    eval_result: Dict[str, Any] = field(default_factory=dict)
    judge_verdict: str = "untested"
    judge_reasoning: str = ""
    judge_score: float = 0.0
    resulting_state_id: Optional[str] = None
    score: Optional[float] = None
    state_id: Optional[str] = None
    whether_execute_success: Optional[bool] = None


@dataclass
class Hypothesis:


    hypothesis_id: str
    observation_id: str
    claim: str = ""
    mechanism: str = ""
    hypothesis_type: str = "other"
    factual_premises: List[Dict[str, Any]] = field(default_factory=list)
    diagnostic_criteria: List[Dict[str, Any]] = field(default_factory=list)
    factual_premise_results: List[Dict[str, Any]] = field(default_factory=list)
    evidence_plan: Dict[str, Any] = field(default_factory=dict)
    evidence_bundle: Dict[str, Any] = field(default_factory=dict)
    verdict_details: Dict[str, Any] = field(default_factory=dict)
    requested_metrics: List[RequestedMetricSpec] = field(default_factory=list)
    support_status: str = "untested"
    utility_status: str = "unknown"
    status: str = "open"
    reasoning: str = ""
    solution_ids: List[str] = field(default_factory=list)
    remaining_solution_ids: List[str] = field(default_factory=list)


@dataclass
class Observation:


    observation_id: str
    state_id: str
    description: str
    status: str = "open"
    hypothesis_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FactorEntry:


    factor_id: str
    expression: str
    family: str
    stats: Dict[str, float] = field(default_factory=dict)
    source_solution_id: Optional[str] = None
    status: str = "validated"
