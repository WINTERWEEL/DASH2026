import json
import sys
import os

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from qagent.llm.client import get_llm_response
from qagent.execution.edit_scope import ChangeScope, normalize_change_scope
from typing import Any, Dict, List, Optional


SYSTEM_MESSAGE = """
You are an Expert Quantitative Researcher and the Lead AI Diagnostic Agent for Automated Alpha Improvement.

Adopt a rigorous quantitative-research style:
- Be concise and mechanism-driven.
- Focus on tradable alpha intuition, not generic finance comments.

"""

USER_MESSAGE = """

Observation:
{observation}

Diagnosis Hypothesis:
{diagnosis_hypothesis}

Iteration Change Scope:
{change_scope}

Scope-Aware Experiment Context:
{solution_context}

Previous Solutions on Current State:
{previous_solutions}

Treat the Diagnosis Hypothesis as the working causal explanation of the failure mode in
the Observation. Propose one coherent, complete intervention plan intended to resolve
that failure mode, or abstain when no credible corrective intervention is executable.
The plan must be grounded in the hypothesis evidence, its `support_status`, the
scope-aware experiment context. Among plans with comparable
expected effectiveness, prefer the one requiring fewer LLM, code-editing, debugging,
training-compute, and runtime resources.

{factor_constraint}

Requirements:
- Return one JSON object, never a list.
- For `support_status="supported"`, propose a corrective intervention that targets the established mechanism.
- For `support_status="uncertain"`, propose a corrective intervention that would resolve the observed failure mode if the mechanism is true, with success criteria that distinguish improvement consistent with the mechanism from failure. Do not abstain merely because the hypothesis is uncertain.
- Use `status="propose"` when a concrete intervention with falsifiable success criteria is available.
- Use `status="abstain"` only when the hypothesis is not actionable under the current scope or when only speculative/padding changes are available.
- A proposed plan must include:
  - `type`: `"factor"` or `"model"`, subject to Iteration Change Scope.
  - `intervention_summary`: a concise description of the complete intervention.
  - `mechanism`: why the intervention should resolve the diagnosed failure mode.
  - `scope_rationale`: why the selected edit surface is effective and resource-efficient.
  - `change_set`: the concrete, coordinated code/config changes needed to implement the mechanism.
  - `target_components`: concrete editable components expected to change.
  - `expected_metric_effects`: directional, falsifiable metric changes expected after execution.
  - `implementation_notes`: important constraints for implementing the idea.
  - `success_criteria`: checks that distinguish a successful implementation from a merely runnable one.
- One plan means one causal mechanism, not one parameter, one code edit, or one file. The `change_set` must contain every coordinated edit required to make that mechanism operational end to end.
- Do not split a meaningful intervention into micro-ideas, and do not bundle independent mechanisms into a broad rewrite.
- Do not return an idea menu. Commit to concrete choices: avoid unresolved alternatives such as "for example", "e.g.", "such as", or "A or B" in `intervention_summary` and `change_set`.
- Do not merely name a factor family, tuning direction, or objective. Specify enough detail that a code-editing agent can implement the plan without inventing the research design.
- Use the Scope-Aware Experiment Context to avoid proposing factors or transformations already present on the current evolution surface.
- Use Previous Solutions on Current State to avoid repeating previously proposed interventions, including plans with `outcome.status="pending"`.
- The new intervention must be materially different in mechanism or implementation from prior solutions; do not produce a renamed or lightly parameter-adjusted duplicate.
- If `type` is `"factor"`, the intervention must only propose a new factor or one coordinated factor family.
- Factor plans must specify the exact input columns, transformations, windows/lags, normalization or interaction, output names, and point-in-time constraints for each coordinated factor.
- Factor plans may use only the context's `available_columns`; do not request labels, weights, future data, or unavailable fundamentals. Prefer an explicit feasible proxy over an impossible input.
- Factor plans must not suggest retraining tricks, tuning, loss changes, or evaluation changes.
- Model plans must not introduce or modify feature construction.
- Model plans must specify exact config/code changes rather than qualitative directions such as "increase capacity" or "reduce regularization".
- `success_criteria` must check both implementation integrity and whether the diagnosed failure mode improves against the current baseline.
- Keep the plan concrete, mechanism-driven, and clearly linked to the observation/hypothesis.

Proposal Output Format:
{
  "status": "propose",
  "type": "factor",
  "intervention_summary": "<description>",
  "mechanism": "<single causal mechanism>",
  "scope_rationale": "<why this edit surface is effective and resource-efficient>",
  "change_set": ["<coordinated change>"],
  "target_components": ["{factor_target}"],
  "expected_metric_effects": ["<directional metric prediction>"],
  "implementation_notes": ["<constraint>"],
  "success_criteria": ["<falsifiable check>"]
}

Abstain Output Format:
{
  "status": "abstain",
  "abstain_reason": "<why no credible intervention is justified under the current scope>"
}
"""


BATCH_USER_MESSAGE = """
Diagnosis Tasks:
{diagnosis_tasks}

Iteration Change Scope:
{change_scope}

Shared Scope-Aware Experiment Context:
{solution_context}

Previous Solutions on Current State:
{previous_solutions}

Task:
For EACH diagnosis task, treat its hypothesis as the working causal explanation of the
failure mode in its observation. Propose one coherent, complete intervention plan
intended to resolve that failure mode, or abstain when no credible corrective
intervention is executable. Preserve the exact supplied `hypothesis_id` in every output
plan. Among comparably effective plans, prefer lower LLM, code-editing, debugging,
training-compute, and runtime cost.

Common requirements:
- Ground each complete corrective mechanism in its observation, hypothesis evidence,
  support status; uncertain diagnoses still require a corrective plan
  if true and falsifiable success criteria.
- Do not return alternatives, unrelated bundles, micro-edits, or duplicate Previous
  Solutions. Previous Solutions are siblings, not state inherited by the current plan.
- Populate the schema below. Success criteria must check implementation integrity and
  directional improvement against the parent state.

Scope rules:
- Scope F: every proposed plan must use `type="factor"` and target only the context's `evolution_surface`. Do not change model, trainer, loss, or config.
- Scope N: every proposed plan must use `type="model"`; do not create or modify features. Target only editable model/config paths.
- Scope M: choose `factor`, `model`, or `mixed` to resolve the diagnosed failure mode; among comparably effective plans, choose the lowest estimated end-to-end resource cost. Judge the concrete plan, not its label.
- As a soft prior, FactorBase factor interventions are often more efficient than model changes because they avoid model-code proposal/debugging; override this prior when the concrete plan's expected effectiveness or end-to-end cost indicates otherwise.
- Factor plans use only available columns and exact PIT-safe trailing constructions;
  `factor_base` is consumed by `gen_factor`, not edited. Model plans use exact editable
  model/config paths and add no features. Mixed subplans must jointly address one
  mechanism and the model section must remain valid if all proposed factors fail gating.
- Targets must be exact allowed paths: `factor_base`, `factor.py`, `config.yaml`,
  `backends/ml/model.py`, `backends/dl/model.py`, or `backends/dl/loss.py`.

Output Format (strict JSON, no markdown/code fences):
{
  "plans": [
    {
      "hypothesis_id": "<exact supplied hypothesis_id>",
      "status": "propose",
      "type": "factor" | "model" | "mixed",
      "intervention_summary": "<complete intervention>",
      "mechanism": "<single causal mechanism>",
      "scope_rationale": "<cost-aware surface rationale; use coupling_rationale for mixed>",
      "change_set": ["<concrete coordinated change>"],
      "target_components": ["<exact editable target>"],
      "factor_intervention": {
        "summary": "<required only for mixed>",
        "mechanism": "<factor-side mechanism>",
        "change_set": ["<exact factor construction>"],
        "expected_metric_effects": ["<directional effect>"],
        "implementation_notes": ["<PIT constraint>"],
        "success_criteria": ["<factor check>"]
      },
      "model_intervention": {
        "summary": "<required only for mixed>",
        "mechanism": "<model-side mechanism>",
        "change_set": ["<exact code/config change>"],
        "target_components": ["<editable model/config path>"],
        "expected_metric_effects": ["<directional effect>"],
        "implementation_notes": ["<compatibility constraint>"],
        "success_criteria": ["<model check>"]
      },
      "expected_metric_effects": ["<directional prediction>"],
      "implementation_notes": ["<implementation constraint>"],
      "success_criteria": ["<falsifiable check>"]
    },
    {
      "hypothesis_id": "<exact supplied hypothesis_id>",
      "status": "abstain",
      "abstain_reason": "<why no credible scoped intervention exists>"
    }
  ]
}

Omit `factor_intervention` and `model_intervention` for factor-only and model-only plans.
Return exactly one plan entry for every supplied diagnosis task.
"""

_SCOPE_CONSTRAINT_MAP = {
    ChangeScope.FACTOR_ONLY: (
        'Scope F: the plan MUST be factor-related (type="factor"). '
        "Do NOT propose any model, training, pipeline, or other non-factor changes."
    ),
    ChangeScope.MODEL_ONLY: (
        'Scope N: the plan MUST use type="model" and may target model, loss, training, or editable config. '
        "Do NOT propose, create, or modify factors or feature engineering."
    ),
}


def gen_prompt(
    observation: Any,
    diagnosis_hypothesis: Any,
    solution_context: Dict[str, Any],
    change_scope: object = "M",
    previous_solutions: Optional[Dict[str, Any]] = None,
) -> str:
    normalized_scope = normalize_change_scope(change_scope)
    if normalized_scope is ChangeScope.MIXED:
        from qagent.llm.prompts.gen_mixed_solution import gen_mixed_prompt

        return gen_mixed_prompt(
            observation=observation,
            diagnosis_hypothesis=diagnosis_hypothesis,
            solution_context=solution_context,
            previous_solutions=previous_solutions,
        )
    factor_target = str(solution_context.get("evolution_surface") or "factor.py")
    factor_constraint = _SCOPE_CONSTRAINT_MAP[normalized_scope]
    if normalized_scope is ChangeScope.FACTOR_ONLY:
        factor_constraint += (
            f' The sole `target_components` entry MUST be "{factor_target}", matching '
            "Scope-Aware Experiment Context.evolution_surface."
        )
    return (
        USER_MESSAGE.replace("{observation}", json.dumps(observation, ensure_ascii=False, indent=2, default=str))
        .replace("{diagnosis_hypothesis}", json.dumps(diagnosis_hypothesis, ensure_ascii=False, indent=2, default=str))
        .replace("{solution_context}", json.dumps(solution_context, ensure_ascii=False, indent=2, default=str))
        .replace(
            "{previous_solutions}",
            json.dumps(previous_solutions or {}, ensure_ascii=False, indent=2, default=str),
        )
        .replace("{change_scope}", normalized_scope.value)
        .replace("{factor_constraint}", factor_constraint)
        .replace("{factor_target}", factor_target)
    )

def gen_intervention_plan(
    observation: Any,
    diagnosis_hypothesis: Any,
    solution_context: Dict[str, Any],
    llm,
    change_scope: object = "M",
    previous_solutions: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if normalize_change_scope(change_scope) is ChangeScope.MIXED:
        from qagent.llm.prompts.gen_mixed_solution import gen_mixed_intervention_plan

        return gen_mixed_intervention_plan(
            observation=observation,
            diagnosis_hypothesis=diagnosis_hypothesis,
            solution_context=solution_context,
            llm=llm,
            previous_solutions=previous_solutions,
        )
    prompt = gen_prompt(
        observation,
        diagnosis_hypothesis,
        solution_context,
        change_scope=change_scope,
        previous_solutions=previous_solutions,
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm)
    if isinstance(response, dict):
        return response
    return None


def gen_intervention_plans_batch(
    diagnosis_tasks: List[Dict[str, Any]],
    solution_context: Dict[str, Any],
    llm,
    change_scope: object = "M",
    previous_solutions: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:

    normalized_scope = normalize_change_scope(change_scope)
    formatted_tasks = []
    expected_ids = set()
    for task in diagnosis_tasks:
        hypothesis_id = str(task.get("hypothesis_id", "")).strip()
        if not hypothesis_id:
            continue
        expected_ids.add(hypothesis_id)
        formatted_tasks.append(
            {
                "hypothesis_id": hypothesis_id,
                "observation": task.get("observation") or {},
                "diagnosis_hypothesis": task.get("diagnosis_hypothesis") or {},
            }
        )
    prompt = (
        BATCH_USER_MESSAGE.replace(
            "{diagnosis_tasks}",
            json.dumps(formatted_tasks, ensure_ascii=False, separators=(",", ":"), default=str),
        )
        .replace("{change_scope}", normalized_scope.value)
        .replace(
            "{solution_context}",
            json.dumps(solution_context, ensure_ascii=False, separators=(",", ":"), default=str),
        )
        .replace(
            "{previous_solutions}",
            json.dumps(previous_solutions or {}, ensure_ascii=False, separators=(",", ":"), default=str),
        )
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm, max_retries=2)
    raw_plans = response.get("plans", []) if isinstance(response, dict) else []
    plans: Dict[str, Dict[str, Any]] = {}
    for raw_plan in raw_plans if isinstance(raw_plans, list) else []:
        if not isinstance(raw_plan, dict):
            continue
        hypothesis_id = str(raw_plan.get("hypothesis_id", "")).strip()
        if hypothesis_id in expected_ids and hypothesis_id not in plans:
            plans[hypothesis_id] = raw_plan
    return plans
