import json
from typing import Any, Dict, List

from qagent.llm.client import get_llm_response


SYSTEM_MESSAGE = """You are an expert quantitative researcher planning the minimum evidence needed to test causal hypotheses.

Use existing metric-schema values before requesting computation. Reuse registered metric skills before proposing a new metric. Do not make a verdict.
"""


USER_MESSAGE = """
Observation:
{observation}

Hypotheses and criteria that still need evidence:
{hypotheses}

Metric Schema Catalog (exact paths and current values):
{schema_catalog}

Registered Metric Skills (exact skill IDs):
{skill_catalog}

Execution Context:
{execution_context}

Task:
Create an evidence plan for every supplied diagnostic criterion.

Rules:
- First select exact `metric_path` values from Metric Schema Catalog when they can evaluate the criterion.
- Request a supplemental metric only when the schema catalog is insufficient.
- For each hypothesis_id, request at most {n_metrics} supplemental metrics across all of its criteria. Each hypothesis has an independent quota, and zero is valid.
- Prefer an exact registered `skill_id`; set `skill_id` to null only when no registered skill can compute the required evidence.
- A registered skill has fixed semantics described in Registered Metric Skills. Reuse it only when that exact description computes the requested quantity. For example, a `Rank IC` skill defined on `yhat` and `y` cannot compute the Rank IC of an input feature and `y`; use null in that case.
- Never invent a skill ID, schema path, split, column, date range, or universe.
- Each supplemental metric must select exactly one split.
- `date_range` must contain exactly one configured range belonging to that split. Prefer its `valid_range` unless the criterion explicitly requires training data.
- Metric execution receives a dataframe already sliced to that one split, date range,
  and universe. Never request code that expects a `split`, `train`, or `valid`
  indicator column, and never interpret `w` as a train/validation indicator.
- If a criterion must compare train and validation, use separate scope-local metric
  requests for the two configured ranges. Do not ask one metric function to split
  or compare the dataframe internally.
- Never return an empty `date_range`.
- Do not write Python code or metric expressions.
- Each supplemental metric must test a specific support or refute condition, not broadly explore the data.
- A metric error or missing value will remain unresolved evidence.

Output Format (strict JSON, no markdown/code fences):
{
  "criterion_plans": [
    {
      "hypothesis_id": "<exact supplied hypothesis_id>",
      "criterion_id": "<exact supplied criterion_id>",
      "schema_metric_paths": ["<exact path from Metric Schema Catalog>"],
      "supplemental_metrics": [
        {
          "skill_id": "<exact registered skill ID or null>",
          "name": "<short metric name>",
          "description": "<precise diagnostic quantity, no code>",
          "columns": ["<available column>"],
          "tags": ["<metric category>"],
          "expectation": "<support and refute interpretation>",
          "split": ["split_1"],
          "date_range": [[20050101, 20141231]],
          "universe": "<available universe>"
        }
      ]
    }
  ]
}
"""

BATCH_USER_MESSAGE = USER_MESSAGE.replace(
    "Observation:\n{observation}",
    "Observations (each hypothesis includes its observation_id):\n{observations}",
).replace(
    "Create an evidence plan for every supplied diagnostic criterion.",
    "Create an evidence plan for every supplied diagnostic criterion across all observations. Judge each criterion only in the context of its linked observation_id.",
)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def prompt_evidence_plan(
    observation: Dict[str, Any],
    hypotheses: List[Dict[str, Any]],
    schema_catalog: List[Dict[str, Any]],
    skill_catalog: List[Dict[str, Any]],
    execution_context: Dict[str, Any],
    n_metrics: int,
) -> str:
    return (
        USER_MESSAGE.replace("{observation}", _compact_json(observation))
        .replace("{hypotheses}", _compact_json(hypotheses))
        .replace("{schema_catalog}", _compact_json(schema_catalog))
        .replace("{skill_catalog}", _compact_json(skill_catalog))
        .replace("{execution_context}", _compact_json(execution_context))
        .replace("{n_metrics}", str(max(0, int(n_metrics))))
    )


def gen_evidence_plan(
    observation: Dict[str, Any],
    hypotheses: List[Dict[str, Any]],
    schema_catalog: List[Dict[str, Any]],
    skill_catalog: List[Dict[str, Any]],
    execution_context: Dict[str, Any],
    n_metrics: int,
    llm,
) -> Dict[str, Any]:
    prompt = prompt_evidence_plan(
        observation=observation,
        hypotheses=hypotheses,
        schema_catalog=schema_catalog,
        skill_catalog=skill_catalog,
        execution_context=execution_context,
        n_metrics=n_metrics,
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm, max_retries=2)
    if not isinstance(response, dict) or not isinstance(response.get("criterion_plans"), list):
        return {"criterion_plans": []}
    valid_plans = []
    for item in response["criterion_plans"]:
        if not isinstance(item, dict):
            continue
        if not str(item.get("hypothesis_id", "")).strip():
            continue
        if not str(item.get("criterion_id", "")).strip():
            continue
        if not isinstance(item.get("schema_metric_paths"), list):
            continue
        if not isinstance(item.get("supplemental_metrics"), list):
            continue
        valid_plans.append(item)
    return {"criterion_plans": valid_plans}


def gen_evidence_plan_batch(
    observations: List[Dict[str, Any]],
    hypotheses: List[Dict[str, Any]],
    schema_catalog: List[Dict[str, Any]],
    skill_catalog: List[Dict[str, Any]],
    execution_context: Dict[str, Any],
    n_metrics: int,
    llm,
) -> Dict[str, Any]:
    prompt = (
        BATCH_USER_MESSAGE.replace("{observations}", _compact_json(observations))
        .replace("{hypotheses}", _compact_json(hypotheses))
        .replace("{schema_catalog}", _compact_json(schema_catalog))
        .replace("{skill_catalog}", _compact_json(skill_catalog))
        .replace("{execution_context}", _compact_json(execution_context))
        .replace("{n_metrics}", str(max(0, int(n_metrics))))
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm, max_retries=2)
    if not isinstance(response, dict) or not isinstance(response.get("criterion_plans"), list):
        return {"criterion_plans": []}
    valid_plans = []
    for item in response["criterion_plans"]:
        if not isinstance(item, dict):
            continue
        if not str(item.get("hypothesis_id", "")).strip():
            continue
        if not str(item.get("criterion_id", "")).strip():
            continue
        if not isinstance(item.get("schema_metric_paths"), list):
            continue
        if not isinstance(item.get("supplemental_metrics"), list):
            continue
        valid_plans.append(item)
    return {"criterion_plans": valid_plans}
