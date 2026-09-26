import json
from typing import Any, Dict, List

from qagent.llm.client import get_llm_response


SYSTEM_MESSAGE = """You are a skeptical quantitative researcher evaluating competing causal hypotheses through falsification.

Actively look for grounded evidence that contradicts each hypothesis before considering support. Judge only from the supplied evidence bundles. Compatibility with an observation is not proof of its cause.
"""


USER_MESSAGE = """
Observation:
{observation}

Competing Hypotheses:
{hypotheses}

Verified Evidence Bundles:
{evidence_bundles}

Task:
Evaluate all hypotheses jointly using a falsification-first process so that alternative explanations are considered consistently.

Verdict rules:
- `supported`: direct evidence satisfies the diagnostic criteria, no factual premise is refuted, and the evidence meaningfully favors this mechanism over the supplied alternatives.
- `refuted`: a factual premise is false or direct evidence satisfies a refutation condition.
- `uncertain`: evidence is merely compatible, criteria are missing, metric computation failed, or competing explanations remain unresolved.
- Test `refute_if` first for every criterion. A clear grounded metric contradiction is decisive and must reject the hypothesis, even if other metrics are merely compatible with it.
- Do not rescue a contradicted hypothesis with an unmeasured caveat, a possible alternative version of its mechanism, or a weaker reinterpretation of its original claim.
- Missing or inconclusive evidence is not refutation. Use `uncertain` when neither condition is positively matched.
- Never treat an error, null value, absent criterion, or restatement of the observation as support.
- Evaluate every diagnostic criterion and return every supplied criterion ID exactly once.
- For each criterion, first compare the observed evidence literally with its `support_if` and `refute_if`, then set `condition_match` to `support_if`, `refute_if`, or `neither`.
- Evidence matching `refute_if` must use `condition_match: refute_if`, even when the hypothesis cannot be ruled out in every possible sense. Do not weaken an explicit refutation match to `neither` or `uncertain`.
- Failure to match `support_if` is not by itself refutation. Use `neither` unless the evidence positively matches `refute_if`.
- Never reverse, reinterpret, or replace the supplied condition directions. Example: if `support_if` says train variance is substantially higher, `refute_if` says train and validation variance are similar, and the evidence says they are similar, the match is `refute_if`.
- If any diagnostic criterion matches `refute_if`, the hypothesis verdict must be `refuted`.
- Use only `evidence_id` values present in the supplied bundles as evidence references.
- Return one result for every supplied hypothesis ID.

Output Format (strict JSON, no markdown/code fences):
{
  "verdicts": [
    {
      "hypothesis_id": "<exact supplied hypothesis_id>",
      "verdict": "supported" | "refuted" | "uncertain",
      "criteria_evaluation": [
        {
          "criterion_id": "C1",
          "condition_match": "support_if" | "refute_if" | "neither",
          "evidence_refs": ["<evidence_id from bundle>"],
          "observed_result": "<brief factual summary of the cited evidence>",
          "reason": "<brief criterion-level deduction>"
        }
      ],
      "falsification_summary": "<strongest grounded contradiction checked and whether it was decisive>",
      "reason": "<brief overall causal judgement>"
    }
  ]
}
"""

BATCH_USER_MESSAGE = USER_MESSAGE.replace(
    "Observation:\n{observation}",
    "Observations (match hypotheses by observation_id):\n{observations}",
).replace(
    "Evaluate all hypotheses jointly using a falsification-first process so that alternative explanations are considered consistently.",
    "Evaluate all hypotheses in one response using a falsification-first process. Compare alternatives linked to the same observation, but never use one observation as evidence for another.",
)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def prompt_joint_verdict(
    observation: Dict[str, Any],
    hypotheses: List[Dict[str, Any]],
    evidence_bundles: List[Dict[str, Any]],
) -> str:
    return (
        USER_MESSAGE.replace("{observation}", _compact_json(observation))
        .replace("{hypotheses}", _compact_json(hypotheses))
        .replace("{evidence_bundles}", _compact_json(evidence_bundles))
    )


def gen_joint_verdict(
    observation: Dict[str, Any],
    hypotheses: List[Dict[str, Any]],
    evidence_bundles: List[Dict[str, Any]],
    llm,
) -> Dict[str, Any]:
    prompt = prompt_joint_verdict(observation, hypotheses, evidence_bundles)
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm, max_retries=2)
    if not isinstance(response, dict) or not isinstance(response.get("verdicts"), list):
        return {"verdicts": []}
    return response


def gen_joint_verdict_batch(
    observations: List[Dict[str, Any]],
    hypotheses: List[Dict[str, Any]],
    evidence_bundles: List[Dict[str, Any]],
    llm,
) -> Dict[str, Any]:
    prompt = (
        BATCH_USER_MESSAGE.replace("{observations}", _compact_json(observations))
        .replace("{hypotheses}", _compact_json(hypotheses))
        .replace("{evidence_bundles}", _compact_json(evidence_bundles))
    )
    response = get_llm_response(prompt, SYSTEM_MESSAGE, llm, max_retries=2)
    if not isinstance(response, dict) or not isinstance(response.get("verdicts"), list):
        return {"verdicts": []}
    return response
