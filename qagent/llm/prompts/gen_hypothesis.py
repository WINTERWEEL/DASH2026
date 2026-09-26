from __future__ import annotations

import json
from typing import Any, Dict, List

from qagent.llm.client import get_llm_response


SYSTEM_MESSAGE = """You are an expert quantitative researcher focused on alpha discovery and prediction-performance diagnosis.

Generate provisional, competing, and falsifiable causal hypotheses.
Do not judge whether a hypothesis is supported, refuted, or uncertain.
Distinguish an observed outcome from its possible cause, and do not treat compatibility as causal evidence.
"""


USER_MESSAGE = """
Experiment Snapshot:
{experiment_snapshot}

{pit_universe_guidance}

Observation:
{observation}

Prior Attempts on Current State:
{prior_reasoning_history}

Task:
Generate EXACTLY {n_hypotheses} mutually competing hypotheses that could explain the observation.

Requirements:
- Each hypothesis must contain exactly one primary causal mechanism.
- Hypotheses must be testable using current-state outputs or additional diagnostic metrics.
- Generate hypotheses only. Do not assign a verdict or support status.
- A train-validation gap alone cannot distinguish overfitting, underfitting, weak features, or regime shift.
- `features.generated_factor_count = 0` does not mean that the model has no input features; inspect `features.base_inputs`.
- Do not claim information leakage unless the Experiment Snapshot contains direct evidence of future-data access.
- `factual_premises` must be machine-checkable facts from the Experiment Snapshot or Observation.
- For each premise, use `source` exactly `experiment_snapshot` or `observation`, and provide a path, an allowed `operator`, and `expected`.
- Experiment Snapshot paths are dot-separated object paths such as `model.parameters.max_depth`.
- Observation paths are limited to `pattern`, `severity`, `scope`, `category`, or an indexed evidence field such as `evidence[0].metric_path` and `evidence[0].value`.
- Do not label a Metric Schema path such as `cross_split_summary.*` as an Observation path. Metric values cited by the Observation must be accessed through the indexed `evidence` entries.
- Use `contains` rather than `eq` when checking that a mapping or list contains a required subset.
- Allowed premise operators are `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`, `in`, and `exists`.
- `diagnostic_criteria` must define both a measurable supporting result and a measurable refuting result.
- Give each criterion a stable ID (`C1`, `C2`, ...).
- `existing_evidence_refs` must list every exact Metric Schema path already present in Observation evidence that is sufficient to evaluate the criterion. Use an empty list when that evidence is insufficient.
- Diagnostic criteria must evaluate the current state. Do not include proposed model changes or post-intervention outcomes.
- Every diagnostic test must be computable in one pass from the current experiment snapshot, existing train/validation predictions, targets, weights, or input columns.
- Do not require retraining, hyperparameter changes, ablations, shuffled/time-permuted datasets, new candidate execution, or comparisons with a model that has not already run.
- If a causal mechanism can only be proven by intervention, use a measurable current-state proxy and make inconclusive proxy results `uncertain`.
- The hypotheses must require meaningfully different evidence to distinguish them; do not produce paraphrases.
- Consult prior attempts, including their observations, hypotheses, `support_status`/`accepted_for_solution`, interventions, and `outcome.status`.
- Do not repeat or paraphrase a prior causal claim. Propose mechanisms that are materially different from prior supported, uncertain, and refuted hypotheses.
- Treat refuted history as a mechanism to avoid, not as evidence for reversing the same claim.

Allowed `hypothesis_type` values:
[
  "model_capacity",
  "regularization",
  "feature_signal",
  "regime_dependence",
  "training_dynamics",
  "data_quality",
  "prediction_distribution",
  "objective_alignment",
  "other"
]

Output Format (Strict JSON, no markdown/code fences):
[
  {
    "claim": "<concise causal hypothesis>",
    "mechanism": "<how the proposed cause produces the observation>",
    "hypothesis_type": "<one allowed value>",
    "factual_premises": [
      {
        "premise_id": "P1",
        "fact": "<concrete fact>",
        "source": "experiment_snapshot",
        "path": "model.parameters.max_depth",
        "operator": "eq",
        "expected": 2
      }
    ],
    "diagnostic_criteria": [
      {
        "criterion_id": "C1",
        "test": "<current-state diagnostic test>",
        "support_if": "<measurable result that supports the hypothesis>",
        "refute_if": "<measurable result that refutes the hypothesis>",
        "existing_evidence_refs": [
          "splits.split_1.valid.alpha_strength.rankic_mean"
        ]
      }
    ]
  }
]
"""


BATCH_USER_MESSAGE = """
Experiment Snapshot:
{experiment_snapshot}

{pit_universe_guidance}

Observations:
{observations}

Prior Attempts on Current State:
{prior_reasoning_history}

Task:
For EACH supplied observation, generate up to {n_hypotheses} mutually competing
hypotheses that could explain that observation. Aim for exactly {n_hypotheses}
when distinct, testable mechanisms are available.

Requirements:
- Return hypotheses for every supplied `observation_id`; never move a hypothesis to a different observation.
- Each hypothesis must contain exactly one primary causal mechanism.
- Generate hypotheses only. Do not assign a verdict or support status.
- Hypotheses must be testable using current-state outputs or additional diagnostic metrics.
- A train-validation gap alone cannot distinguish overfitting, underfitting, weak features, or regime shift.
- `features.generated_factor_count = 0` does not mean that the model has no input features; inspect `features.base_inputs`.
- Do not claim information leakage unless the Experiment Snapshot contains direct evidence of future-data access.
- `factual_premises` must be machine-checkable facts from the Experiment Snapshot or the hypothesis's own Observation.
- Premise `source` must be exactly `experiment_snapshot` or `observation`; include a valid path, operator, and expected value.
- Experiment Snapshot paths are dot-separated. Observation paths are limited to `pattern`, `severity`, `scope`, `category`, or indexed `evidence` fields.
- Use `contains` rather than `eq` when checking that a mapping or list contains a required subset.
- Allowed premise operators: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`, `in`, `exists`.
- Every diagnostic criterion needs a stable ID and measurable `support_if` and `refute_if` conditions.
- `existing_evidence_refs` must contain exact Metric Schema paths already cited by that observation, or be empty.
- Criteria must evaluate the current state in one pass. Do not require retraining, ablations, hyperparameter changes, new candidate execution, or unseen models.
- The hypotheses for one observation must require meaningfully different evidence; do not produce paraphrases.
- Consult prior attempts and avoid repeating prior supported, uncertain, or refuted causal mechanisms.

Allowed `hypothesis_type` values:
[
  "model_capacity", "regularization", "feature_signal", "regime_dependence",
  "training_dynamics", "data_quality", "prediction_distribution",
  "objective_alignment", "other"
]

Output Format (Strict JSON, no markdown/code fences):
{
  "hypotheses": [
    {
      "observation_id": "<exact supplied observation_id>",
      "claim": "<concise causal hypothesis>",
      "mechanism": "<how the cause produces the observation>",
      "hypothesis_type": "<one allowed value>",
      "factual_premises": [
        {
          "premise_id": "P1",
          "fact": "<concrete fact>",
          "source": "experiment_snapshot",
          "path": "model.parameters.max_depth",
          "operator": "eq",
          "expected": 2
        }
      ],
      "diagnostic_criteria": [
        {
          "criterion_id": "C1",
          "test": "<current-state diagnostic test>",
          "support_if": "<measurable supporting result>",
          "refute_if": "<measurable refuting result>",
          "existing_evidence_refs": []
        }
      ]
    }
  ]
}
"""


_ALLOWED_HYPOTHESIS_TYPES = {
    "model_capacity",
    "regularization",
    "feature_signal",
    "regime_dependence",
    "training_dynamics",
    "data_quality",
    "prediction_distribution",
    "objective_alignment",
    "other",
}
_REQUIRED_KEYS = {
    "claim",
    "mechanism",
    "hypothesis_type",
    "factual_premises",
    "diagnostic_criteria",
}


def _pit_universe_guidance(experiment_snapshot: Dict[str, Any]) -> str:
    universe = experiment_snapshot.get("universe") if isinstance(experiment_snapshot, dict) else None
    if not isinstance(universe, dict) or universe.get("mode") != "point_in_time":
        return ""
    return (
        "PIT Universe Interpretation:\n"
        "- Sparse row membership is intentional; absence means outside that date's universe.\n"
        "- Do not diagnose missing data, survivorship bias, or composition drift solely from "
        "sparse membership. Such a hypothesis requires direct, measurable membership evidence."
    )


def prompt_hypothesis(
    experiment_snapshot: Dict[str, Any],
    observation: Dict[str, Any],
    n_hypotheses: int = 2,
    prior_reasoning_history: Dict[str, Any] | None = None,
) -> str:
    return (
        USER_MESSAGE.replace(
            "{experiment_snapshot}",
            json.dumps(experiment_snapshot, ensure_ascii=False, indent=2, default=str),
        )
        .replace("{pit_universe_guidance}", _pit_universe_guidance(experiment_snapshot))
        .replace(
            "{observation}",
            json.dumps(observation, ensure_ascii=False, indent=2, default=str),
        )
        .replace(
            "{prior_reasoning_history}",
            json.dumps(prior_reasoning_history or {}, ensure_ascii=False, indent=2, default=str),
        )
        .replace("{n_hypotheses}", str(n_hypotheses))
    )


def _is_valid_hypothesis(item: Any) -> bool:
    if not isinstance(item, dict) or not _REQUIRED_KEYS.issubset(item):
        return False
    if not all(str(item.get(key, "")).strip() for key in ("claim", "mechanism", "hypothesis_type")):
        return False
    if item.get("hypothesis_type") not in _ALLOWED_HYPOTHESIS_TYPES:
        return False
    premises = item.get("factual_premises")
    if not isinstance(premises, list) or not premises:
        return False
    allowed_operators = {"eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "exists"}
    if not all(
        isinstance(premise, dict)
        and all(
            str(premise.get(key, "")).strip()
            for key in ("premise_id", "fact", "source", "path", "operator")
        )
        and premise.get("source") in {"experiment_snapshot", "observation"}
        and premise.get("operator") in allowed_operators
        and (premise.get("operator") == "exists" or "expected" in premise)
        for premise in premises
    ):
        return False
    criteria = item.get("diagnostic_criteria")
    if not isinstance(criteria, list) or not criteria:
        return False
    return all(
        isinstance(criterion, dict)
        and all(
            str(criterion.get(key, "")).strip()
            for key in ("criterion_id", "test", "support_if", "refute_if")
        )
        and isinstance(criterion.get("existing_evidence_refs"), list)
        for criterion in criteria
    )


def gen_hypothesis(
    experiment_snapshot: Dict[str, Any],
    observation: Dict[str, Any],
    llm,
    n_hypotheses: int = 2,
    prior_reasoning_history: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    prompt = prompt_hypothesis(
        experiment_snapshot=experiment_snapshot,
        observation=observation,
        n_hypotheses=n_hypotheses,
        prior_reasoning_history=prior_reasoning_history,
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm)
    if not isinstance(response, list):
        return []
    return [item for item in response if _is_valid_hypothesis(item)][:n_hypotheses]


def gen_hypotheses_batch(
    experiment_snapshot: Dict[str, Any],
    observations: List[Dict[str, Any]],
    llm,
    n_hypotheses: int = 2,
    prior_reasoning_history: Dict[str, Any] | None = None,
) -> Dict[str, List[Dict[str, Any]]]:

    observation_ids = {
        str(item.get("observation_id"))
        for item in observations
        if isinstance(item, dict) and item.get("observation_id")
    }
    prompt = (
        BATCH_USER_MESSAGE.replace(
            "{experiment_snapshot}",
            json.dumps(experiment_snapshot, ensure_ascii=False, separators=(",", ":"), default=str),
        )
        .replace("{pit_universe_guidance}", _pit_universe_guidance(experiment_snapshot))
        .replace(
            "{observations}",
            json.dumps(observations, ensure_ascii=False, separators=(",", ":"), default=str),
        )
        .replace(
            "{prior_reasoning_history}",
            json.dumps(prior_reasoning_history or {}, ensure_ascii=False, separators=(",", ":"), default=str),
        )
        .replace("{n_hypotheses}", str(max(0, int(n_hypotheses))))
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm, max_retries=2)
    items = response.get("hypotheses", []) if isinstance(response, dict) else []
    grouped: Dict[str, List[Dict[str, Any]]] = {
        observation_id: [] for observation_id in observation_ids
    }
    for item in items if isinstance(items, list) else []:
        observation_id = str(item.get("observation_id", "")) if isinstance(item, dict) else ""
        if observation_id not in grouped or not _is_valid_hypothesis(item):
            continue
        if len(grouped[observation_id]) < n_hypotheses:
            grouped[observation_id].append(item)
    return grouped
