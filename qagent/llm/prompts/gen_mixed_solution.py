
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from qagent.llm.client import get_llm_response


SYSTEM_MESSAGE = """
You are an expert quantitative researcher selecting and designing one intervention
under a flexible factor-and-model search scope. Treat the diagnosis hypothesis as the
working explanation of the failure mode reported in the observation. Return one
complete, actionable JSON intervention plan intended to resolve that failure mode.
Among plans with comparable expected effectiveness, prefer the one that uses fewer
LLM, code-editing, debugging, training-compute, and runtime resources.
""".strip()


USER_MESSAGE = """
Observation:
{observation}

Diagnosis Hypothesis:
{diagnosis_hypothesis}

Scope-Aware Experiment Context:
{solution_context}

Previous Solutions on Current State:
{previous_solutions}

Scope M allows exactly one factor-only, model-only, or coordinated mixed intervention.
Starting from the Diagnosis Hypothesis, propose the plan most likely to resolve the
failure mode in the Observation. Prefer an effective, resource-efficient correction
over a diagnostic probe or an unnecessarily broad rewrite. Do not force both surfaces.
The factor execution route is defined by
`Scope-Aware Experiment Context.factor_context.evolution_surface`: `factor_base` generates and gates factors,
while `factor.py` is edited through the codebase editor.

Failure-resolution and resource policy:
- Prioritize the plan most likely to resolve the diagnosed failure mode.
- When plans are comparably effective, choose the lowest estimated end-to-end resource
  cost. Judge the concrete plan, not its `factor`, `model`, or `mixed` label.
- As a soft prior, FactorBase factor interventions are often more efficient than model
  changes because they avoid model-code proposal/debugging; override this prior when the
  concrete plan's expected effectiveness or end-to-end cost indicates otherwise.
- Previous solutions are sibling attempts, not inherited state; use Experiment Context
  to determine the active factors and model.

Requirements:
- Return one JSON object with `status="propose"` and exactly one `type`: `factor`,
  `model`, or `mixed`; otherwise return the abstain schema below.
- Provide one complete corrective mechanism, not alternatives, unrelated bundles, or
  micro-edits. For an uncertain diagnosis, make the plan corrective if true and its
  success criteria falsifiable.
- `factor`: use only `factor_context.available_columns`; specify exact PIT-safe trailing
  inputs, transformations, windows/lags, normalization, and outputs. Target exactly the
  current `evolution_surface`; `factor_base` is consumed by `gen_factor`, not edited.
- `model`: do not add factors. Specify exact changes only in `config.yaml`,
  `backends/ml/model.py`, `backends/dl/model.py`, or `backends/dl/loss.py`.
- `mixed`: provide independently executable `factor_intervention` and
  `model_intervention` for one shared mechanism. The model section must remain valid and
  still execute against current factors if all proposed factors fail gating.
- Do not modify dataset paths or stable data infrastructure. Every `target_components`
  entry must be an exact allowed relative path; put details in `change_set`.
- Avoid executed or pending Previous Solutions using `outcome.status`.

Factor-only Output Format:
{{
  "status": "propose",
  "type": "factor",
  "intervention_summary": "<complete factor intervention>",
  "mechanism": "<factor mechanism>",
  "scope_rationale": "<why factor construction is adequate and cost-effective>",
  "change_set": ["<exact inputs, trailing construction, output, PIT constraint>"],
  "target_components": ["<exact evolution_surface: factor_base or factor.py>"],
  "expected_metric_effects": ["<directional factor contribution>"],
  "implementation_notes": ["<implementation constraint>"],
  "success_criteria": ["<factor gate and downstream metric check>"]
}}

Model-only Output Format:
{{
  "status": "propose",
  "type": "model",
  "intervention_summary": "<complete model intervention>",
  "mechanism": "<model mechanism>",
  "scope_rationale": "<why model changes justify their cost over a factor-only probe>",
  "change_set": ["<exact model/config change>"],
  "target_components": ["<editable model/config path>"],
  "expected_metric_effects": ["<directional model effect>"],
  "implementation_notes": ["<training or compatibility constraint>"],
  "success_criteria": ["<model and metric check>"]
}}

Mixed Output Format:
{{
  "status": "propose",
  "type": "mixed",
  "intervention_summary": "<complete coupled intervention>",
  "mechanism": "<single causal mechanism>",
  "coupling_rationale": "<why the joint value justifies the added mixed-intervention cost>",
  "factor_intervention": {{
    "summary": "<factor family to generate>",
    "mechanism": "<factor-side mechanism>",
    "change_set": ["<exact inputs, transformations, windows, outputs>"],
    "expected_metric_effects": ["<directional factor contribution>"],
    "implementation_notes": ["<PIT and implementation constraint>"],
    "success_criteria": ["<factor gate and contribution check>"]
  }},
  "model_intervention": {{
    "summary": "<model behavior to change>",
    "mechanism": "<how the model uses the new factors>",
    "change_set": ["<exact coordinated code/config edit>"],
    "target_components": ["<editable model/config path>"],
    "expected_metric_effects": ["<directional model effect>"],
    "implementation_notes": ["<training or compatibility constraint>"],
    "success_criteria": ["<model and combined-result check>"]
  }},
  "expected_metric_effects": ["<combined directional prediction>"],
  "implementation_notes": ["<cross-surface constraint>"],
  "success_criteria": ["<falsifiable combined check against the parent state>"]
}}

Abstain Output Format:
{{
  "status": "abstain",
  "abstain_reason": "<why no credible intervention is justified on any allowed surface>"
}}
""".strip()


def gen_mixed_prompt(
    observation: Any,
    diagnosis_hypothesis: Any,
    solution_context: Dict[str, Any],
    previous_solutions: Optional[Dict[str, Any]] = None,
) -> str:
    values = {
        "observation": observation,
        "diagnosis_hypothesis": diagnosis_hypothesis,
        "solution_context": solution_context,
        "previous_solutions": previous_solutions or {},
    }
    prompt = USER_MESSAGE
    for key, value in values.items():
        prompt = prompt.replace(
            "{" + key + "}",
            json.dumps(value, ensure_ascii=False, indent=2, default=str),
        )
    return prompt


def gen_mixed_intervention_plan(
    observation: Any,
    diagnosis_hypothesis: Any,
    solution_context: Dict[str, Any],
    llm: Any,
    previous_solutions: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    response = get_llm_response(
        gen_mixed_prompt(
            observation=observation,
            diagnosis_hypothesis=diagnosis_hypothesis,
            solution_context=solution_context,
            previous_solutions=previous_solutions,
        ),
        SYSTEM_MESSAGE,
        llm,
    )
    return response if isinstance(response, dict) else None


__all__ = ["gen_mixed_intervention_plan", "gen_mixed_prompt"]
