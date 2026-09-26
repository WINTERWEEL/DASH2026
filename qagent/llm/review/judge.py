import json
import random
from typing import Any, Dict, List, Optional

from qagent.llm.client import get_llm_response


RANK_SYSTEM_MESSAGE = """
You are a senior quant researcher ranking candidate solutions before execution.
Prioritize solutions that are more likely to improve alpha, robust rather than noise-fitting, and feasible to implement safely.
Return valid JSON only.
""".strip()


RANK_USER_TEMPLATE = """
Rank the candidate solutions.

Ranking criteria:
1. The intervention must directly address the non-refuted hypothesis and cite the supplied evidence rather than inventing facts.
   For an uncertain hypothesis, prefer interventions that are both potentially useful and informative about the disputed mechanism.
2. Higher likelihood of improving alpha, with falsifiable expected metric effects, is better.
3. More robust signal and lower risk of noise fitting or future leakage is better.
4. Prefer one coherent causal mechanism with a minimum-meaningful change set; reject both micro-edits with negligible expected impact and bundles of independent mechanisms.
5. Target components must fit the iteration change scope and the success criteria must be feasible to validate.

Do not try to produce precise numeric scores. Relative ordering is enough.

Context:
{context_json}

Return JSON with this schema:
{{
  "ranked_solutions": [
    {{
      "solution_id": "<must be one of the provided ids>",
      "rank": <1-based integer>,
      "reason": "<short explanation>"
    }}
  ]
}}
You must include every provided solution_id exactly once.
""".strip()


def _reasoning_path_payload(reasoning_path: Optional[List[Dict[str, Any]]], whether_include_reasoning_in_rank: bool) -> List[Dict[str, Any]]:
    if not whether_include_reasoning_in_rank or not isinstance(reasoning_path, list):
        return []
    payload: List[Dict[str, Any]] = []
    for step in reasoning_path:
        if not isinstance(step, dict):
            continue
        payload.append(
            {
                "from_state_id": step.get("from_state_id"),
                "observation_id": step.get("observation_id"),
                "observation": step.get("observation"),
                "hypothesis_id": step.get("hypothesis_id"),
                "hypothesis": step.get("hypothesis"),
                "solution_id": step.get("solution_id"),
                "solution": step.get("solution"),
            }
        )
    return payload


def _solution_context(
    observation: Any,
    hypothesis: Any,
    solution: Any,
    whether_include_reasoning_in_rank: bool,
    reasoning_path: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    payload = {
        "solution": {
            "solution_id": getattr(solution, "solution_id", None),
            "solution_type": getattr(solution, "solution_type", ""),
            "change_scope": getattr(solution, "change_scope", ""),
            "description": getattr(solution, "description", ""),
            "mechanism": getattr(solution, "mechanism", ""),
            "scope_rationale": getattr(solution, "scope_rationale", ""),
            "change_set": getattr(solution, "change_set", []),
            "factor_intervention": getattr(solution, "factor_intervention", {}),
            "model_intervention": getattr(solution, "model_intervention", {}),
            "target_components": getattr(solution, "target_components", []),
            "expected_metric_effects": getattr(solution, "expected_metric_effects", []),
            "implementation_notes": getattr(solution, "implementation_notes", []),
            "success_criteria": getattr(solution, "success_criteria", []),
            "validation_checks": getattr(solution, "validation_checks", []),
        },
    }
    observation_metadata = getattr(observation, "metadata", {}) or {}
    verdict_details = getattr(hypothesis, "verdict_details", {}) or {}
    payload["observation"] = {
        "observation_id": getattr(observation, "observation_id", None),
        "description": getattr(observation, "description", ""),
        "category": observation_metadata.get("category", []),
        "evidence": observation_metadata.get("evidence", []),
    }
    payload["hypothesis"] = {
        "hypothesis_id": getattr(hypothesis, "hypothesis_id", None),
        "claim": getattr(hypothesis, "claim", ""),
        "mechanism": getattr(hypothesis, "mechanism", ""),
        "hypothesis_type": getattr(hypothesis, "hypothesis_type", ""),
        "support_status": getattr(hypothesis, "support_status", ""),
        "verdict_reason": verdict_details.get("reason")
        or getattr(hypothesis, "reasoning", ""),
    }
    if whether_include_reasoning_in_rank:
        payload["observation"].update(
            {
                "severity": observation_metadata.get("severity"),
                "scope": observation_metadata.get("scope"),
            }
        )
        payload["hypothesis"].update(
            {
                "factual_premise_results": getattr(
                    hypothesis, "factual_premise_results", []
                ),
                "diagnostic_criteria": getattr(hypothesis, "diagnostic_criteria", []),
                "evidence_bundle": getattr(hypothesis, "evidence_bundle", {}),
                "verdict_details": verdict_details,
            }
        )
        path_payload = _reasoning_path_payload(reasoning_path, True)
        if path_payload and path_payload[-1].get("solution_id") == getattr(
            solution, "solution_id", None
        ):
            path_payload = path_payload[:-1]
        if path_payload:
            payload["recent_prior_reasoning"] = path_payload[-3:]
    return payload


def _uniform_random_order(
    candidate_payloads: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    return random.sample(candidate_payloads, k=len(candidate_payloads))


def rank_solutions(
    parent_state: Any,
    candidate_payloads: List[Dict[str, Any]],
    llm: Any,
    *,
    whether_rank: bool = True,
    whether_include_reasoning_in_rank: bool = True,
    n_solutions: int = 2,
    ranking_max_retries: int = 5,
) -> List[Dict[str, Any]]:
    if not candidate_payloads:
        return []
    selection_count = max(1, int(n_solutions))
    if not whether_rank:
        randomized = _uniform_random_order(candidate_payloads)
        return [
            {
                "solution_id": item["solution"].solution_id,
                "rank": idx + 1,
                "score": float(len(randomized) - idx),
                "reason": "Solution ranking disabled; uniform random order.",
            }
            for idx, item in enumerate(randomized)
        ]

    if len(candidate_payloads) <= selection_count:
        return [
            {
                "solution_id": item["solution"].solution_id,
                "rank": idx + 1,
                "score": float(len(candidate_payloads) - idx),
                "reason": "All candidates fit the execution budget; ranking API skipped.",
            }
            for idx, item in enumerate(candidate_payloads)
        ]

    context = {
        "solutions": [
            _solution_context(
                observation=item["observation"],
                hypothesis=item["hypothesis"],
                solution=item["solution"],
                whether_include_reasoning_in_rank=whether_include_reasoning_in_rank,
                reasoning_path=item.get("reasoning_path"),
            )
            for item in candidate_payloads
        ],
    }
    user_message = RANK_USER_TEMPLATE.format(
        context_json=json.dumps(context, ensure_ascii=False, indent=2, default=str),
    )
    response = get_llm_response(
        user_message,
        RANK_SYSTEM_MESSAGE,
        llm,
        max_retries=max(1, int(ranking_max_retries)),
    )
    if not isinstance(response, dict):
        return [
            {
                "solution_id": item["solution"].solution_id,
                "rank": idx + 1,
                "score": float(len(candidate_payloads) - idx),
                "reason": "LLM ranking failed; fallback to generation order.",
            }
            for idx, item in enumerate(candidate_payloads)
        ]

    ranked_items = response.get("ranked_solutions")
    if not isinstance(ranked_items, list):
        return [
            {
                "solution_id": item["solution"].solution_id,
                "rank": idx + 1,
                "score": float(len(candidate_payloads) - idx),
                "reason": "LLM ranking response missing ranked_solutions; fallback to generation order.",
            }
            for idx, item in enumerate(candidate_payloads)
        ]

    valid_ids = [item["solution"].solution_id for item in candidate_payloads]
    normalized: List[Dict[str, Any]] = []
    seen = set()
    for idx, item in enumerate(ranked_items):
        if not isinstance(item, dict):
            continue
        solution_id = str(item.get("solution_id", "")).strip()
        if solution_id not in valid_ids or solution_id in seen:
            continue
        seen.add(solution_id)
        coarse_score = float(len(valid_ids) - idx)
        normalized.append(
            {
                "solution_id": solution_id,
                "rank": int(item.get("rank", idx + 1) or (idx + 1)),
                "score": coarse_score,
                "reason": str(item.get("reason", "")).strip(),
            }
        )

    missing_ids = [solution_id for solution_id in valid_ids if solution_id not in seen]
    for solution_id in missing_ids:
        normalized.append(
            {
                "solution_id": solution_id,
                "rank": len(normalized) + 1,
                "score": 0.0,
                "reason": "Missing from LLM ranking output; appended as fallback.",
            }
        )
    normalized.sort(key=lambda item: (int(item["rank"]), -float(item["score"])))
    for idx, item in enumerate(normalized):
        item["rank"] = idx + 1
    return normalized
