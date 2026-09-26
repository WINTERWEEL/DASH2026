import json
import sys
import os

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from qagent.llm.client import get_llm_response
from typing import List


SYSTEM_MESSAGE = """
You are an Expert Quantitative Researcher and the Lead AI Diagnostic Agent for Automated Alpha Improvement.

Adopt a rigorous quantitative-research style:
- Be concise and mechanism-driven.
- Focus on tradable alpha intuition, not generic finance comments.

"""

USER_MESSAGE = """

Metrics:
{metrics}

Scope-Aware Experiment Context:
{solution_context}

Infer the current failure mode directly from the provided metrics and scope-aware
experiment context, then propose actionable corrections intended to resolve it. Among
comparably effective corrections, prioritize lower LLM, implementation, debugging,
training-compute, and runtime cost.

You must generate EXACTLY {n_solutions} ideas.

{factor_constraint}

Requirements:
- Each idea must include:
  - `type`: either `"factor"` or a short non-factor type such as `"model"`, `"training"`, `"data"`, `"evaluation"`, `"regularization"`, `"feature_processing"`, etc.
  - `idea_description`: a concise but specific description of the improvement idea.
- If `type` is `"factor"`, the idea_description must ONLY propose generating a NEW factor or factor family.
- Factor ideas must not suggest retraining tricks, tuning, loss changes, or evaluation changes.
- Non-factor ideas should focus on improvements other than introducing a new factor.
- Keep ideas concrete, mechanism-driven, and clearly linked to the provided metrics, factor base, and code configuration.

Output Format:
[
  {
    "type": "factor",
    "idea_description": "<description>"
  },
  {
    "type": "model",
    "idea_description": "<description>"
  }
]
"""

SCOPE_M_USER_MESSAGE = """

Metrics:
{metrics}

Scope-Aware Experiment Context:
{solution_context}

Generate EXACTLY {n_solutions} complete interventions under Scope M. Each intervention
may use `type="factor"`, `type="model"`, or `type="mixed"`. Select each intervention
by expected ability to resolve the failure mode implied by the metrics relative to total
resource cost; do not force a mixed plan merely to use both surfaces.

Failure-resolution and resource policy:
- First require a plan to credibly address the observed failure mode; never choose an
  ineffective plan merely because it is cheap.
- When credible plans are comparably effective, choose the lowest estimated end-to-end
  resource cost. Judge the concrete plan, not its intervention type.
- As a soft prior, FactorBase factor interventions are often more efficient than model
  changes because they avoid model-code proposal/debugging; override this prior when the
  concrete plan indicates otherwise.
- Use a model-only plan when the metrics isolate model behavior and a factor probe would
  not address it comparably well.
- Use a mixed plan when the incremental value of a coherent joint mechanism justifies
  its estimated end-to-end cost, even if a weaker standalone intervention is possible.

Requirements:
- Return one JSON list containing exactly {n_solutions} objects.
- Return complete, materially distinct interventions, not small ideas or menus.
- Factor plans target the current `evolution_surface`; `factor_base` is generated, not
  edited. Model plans target only editable model/config paths.
- Mixed subplans jointly address one mechanism, and the model section must still execute
  against current factors if all proposed factors fail gating.

Output Format:
[
  {{
    "type": "factor",
    "intervention_summary": "<complete factor intervention>",
    "mechanism": "<factor mechanism>",
    "scope_rationale": "<why factor-only is adequate and cost-effective>",
    "change_set": ["<exact trailing factor construction>"],
    "target_components": ["<current evolution_surface>"],
    "expected_metric_effects": ["<factor effect>"],
    "implementation_notes": ["<PIT constraint>"],
    "success_criteria": ["<gate and downstream check>"]
  }},
  {{
    "type": "model",
    "intervention_summary": "<complete model intervention>",
    "mechanism": "<model mechanism>",
    "scope_rationale": "<why the model intervention justifies its added cost>",
    "change_set": ["<exact model/config change>"],
    "target_components": ["<editable model/config path>"],
    "expected_metric_effects": ["<model effect>"],
    "implementation_notes": ["<compatibility constraint>"],
    "success_criteria": ["<metric check>"]
  }},
  {{
    "type": "mixed",
    "intervention_summary": "<complete coupled intervention>",
    "mechanism": "<shared causal mechanism>",
    "coupling_rationale": "<why joint value justifies the mixed-intervention cost>",
    "factor_intervention": {{
      "summary": "<factor family>",
      "mechanism": "<factor mechanism>",
      "change_set": ["<exact factor construction>"],
      "expected_metric_effects": ["<factor contribution>"],
      "implementation_notes": ["<PIT constraint>"],
      "success_criteria": ["<factor gate check>"]
    }},
    "model_intervention": {{
      "summary": "<model change>",
      "mechanism": "<how the model uses the factors>",
      "change_set": ["<exact model/config edit>"],
      "target_components": ["<editable model/config path>"],
      "expected_metric_effects": ["<model effect>"],
      "implementation_notes": ["<compatibility constraint>"],
      "success_criteria": ["<model behavior check>"]
    }},
    "expected_metric_effects": ["<combined directional prediction>"],
    "implementation_notes": ["<cross-surface constraint>"],
    "success_criteria": ["<combined check against the parent>"]
  }}
]
"""

_FACTOR_CONSTRAINT_MAP = {
    "true": (
        'ALL {n_solutions} ideas MUST be factor-related (type="factor"). '
        "Do NOT propose any model, training, pipeline, or other non-factor changes."
    ),
    "false": (
        'ALL {n_solutions} ideas MUST be non-factor-related (e.g. type="model", "training", "data", etc.). '
        "Do NOT propose any new factor or factor family."
    ),
    "mix": (
        "Bias toward factor-related ideas most of the time: they are usually faster to iterate on and integrate. "
        "Propose model, training, or pipeline changes only when clearly necessary—those should be the exception, not the default."
    ),
}


def gen_prompt(
    metrics: list,
    solution_context: dict,
    n_solutions: int = 3,
    whether_factor: str = "mix",
) -> str:
    if str(whether_factor).lower() == "mix":
        return (
            SCOPE_M_USER_MESSAGE.replace(
                "{metrics}",
                json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
            )
            .replace(
                "{solution_context}",
                json.dumps(solution_context, ensure_ascii=False, indent=2, default=str),
            )
            .replace("{n_solutions}", str(n_solutions))
        )
    factor_constraint = _FACTOR_CONSTRAINT_MAP.get(
        str(whether_factor).lower(), _FACTOR_CONSTRAINT_MAP["mix"]
    ).replace("{n_solutions}", str(n_solutions))
    return (
        USER_MESSAGE.replace("{metrics}", json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
        .replace("{solution_context}", json.dumps(solution_context, ensure_ascii=False, indent=2, default=str))
        .replace("{n_solutions}", str(n_solutions))
        .replace("{factor_constraint}", factor_constraint)
    )

def gen_solution_ideas(
    metrics: list,
    solution_context: dict,
    llm,
    n_solutions: int = 3,
    whether_factor: str = "mix",
) -> list:
    prompt = gen_prompt(
        metrics,
        solution_context,
        n_solutions=n_solutions,
        whether_factor=whether_factor,
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm)
    if isinstance(response, list):
        return response
    else:
        return None
