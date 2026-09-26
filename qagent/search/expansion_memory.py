from __future__ import annotations

import copy
import json
import math
import os
import threading
from dataclasses import asdict, fields
from typing import Any, Dict, Iterable, List, Optional

from qagent.execution.edit_scope import allowed_idea_types, normalize_idea_type
from qagent.llm.state.models import (
    Hypothesis,
    Observation,
    RequestedMetricSpec,
    Solution,
)


def _trim_text(value: Any, limit: int = 500) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _dataclass_from_dict(cls, payload: Dict[str, Any]):
    allowed = {field.name for field in fields(cls)}
    return cls(**{key: copy.deepcopy(value) for key, value in payload.items() if key in allowed})


def _hypothesis_from_dict(payload: Dict[str, Any]) -> Hypothesis:
    normalized = copy.deepcopy(payload)
    normalized["requested_metrics"] = [
        _dataclass_from_dict(RequestedMetricSpec, item)
        for item in normalized.get("requested_metrics", [])
        if isinstance(item, dict)
    ]
    return _dataclass_from_dict(Hypothesis, normalized)


def _outcome_status(entry: Dict[str, Any], solution: Dict[str, Any]) -> str:

    if entry.get("execution_status") == "pending":
        return "pending"
    if solution.get("whether_execute_success") is not True:
        return "failed"
    try:
        score = float(solution.get("score"))
    except (TypeError, ValueError):
        return "failed"
    if not math.isfinite(score):
        return "failed"
    return "improved" if score > 0.0 else "degrated"


class StateExpansionMemory:


    VERSION = 2

    def __init__(self, path: str):
        self.path = path
        self.ledger_path = os.path.join(
            os.path.dirname(path), "solution_execution_ledger.jsonl"
        )
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = {
            "version": self.VERSION,
            "states": {},
            "solution_execution_ledger": [],
        }
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if not isinstance(loaded, dict) or not isinstance(loaded.get("states"), dict):
                raise ValueError(f"Invalid state expansion memory: {path}")
            self.data = loaded
        self.data["version"] = self.VERSION
        self.data.setdefault("solution_execution_ledger", [])

    def _state(self, source_state_id: str) -> Dict[str, Any]:
        states = self.data.setdefault("states", {})
        return states.setdefault(
            source_state_id,
            {"observations": {}, "hypotheses": {}, "solutions": {}},
        )

    def _save(self) -> None:
        parent_dir = os.path.dirname(self.path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        temporary_path = self.path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, ensure_ascii=False, indent=2, default=str)
        os.replace(temporary_path, self.path)
        ledger_tmp = self.ledger_path + ".tmp"
        with open(ledger_tmp, "w", encoding="utf-8") as handle:
            for record in self.data.get("solution_execution_ledger", []):
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        os.replace(ledger_tmp, self.ledger_path)

    def record_reasoning(
        self,
        source_state_id: str,
        observations: Iterable[Observation],
        hypotheses: Iterable[Hypothesis],
        candidate_payloads: Iterable[Dict[str, Any]],
        iteration: int,
    ) -> None:
        state = self._state(source_state_id)
        for observation in observations:
            state["observations"][observation.observation_id] = {
                "observation": asdict(observation),
                "generated_iteration": iteration,
            }
        for hypothesis in hypotheses:
            state["hypotheses"][hypothesis.hypothesis_id] = {
                "hypothesis": asdict(hypothesis),
                "generated_iteration": iteration,
            }
        for payload in candidate_payloads:
            solution = payload["solution"]
            state["solutions"][solution.solution_id] = {
                "solution": asdict(solution),
                "observation_id": payload["observation"].observation_id,
                "hypothesis_id": payload["hypothesis"].hypothesis_id,
                "reasoning_path": copy.deepcopy(payload.get("reasoning_path") or []),
                "execution_status": "pending",
                "generated_iteration": iteration,
                "executed_iteration": None,
            }
        self._save()

    def pending_payloads(
        self,
        source_state_id: str,
        change_scope: object,
    ) -> List[Dict[str, Any]]:
        state = self._state(source_state_id)
        compatible_types = allowed_idea_types(change_scope)
        payloads: List[Dict[str, Any]] = []
        for solution_id, entry in sorted(
            state["solutions"].items(),
            key=lambda item: (item[1].get("generated_iteration", 0), item[0]),
        ):
            if entry.get("execution_status") != "pending":
                continue
            solution_payload = entry.get("solution") or {}
            if normalize_idea_type(solution_payload.get("solution_type")) not in compatible_types:
                continue
            observation_entry = state["observations"].get(entry.get("observation_id"), {})
            hypothesis_entry = state["hypotheses"].get(entry.get("hypothesis_id"), {})
            if not observation_entry or not hypothesis_entry:
                continue
            observation = _dataclass_from_dict(
                Observation, observation_entry.get("observation") or {}
            )
            hypothesis = _hypothesis_from_dict(hypothesis_entry.get("hypothesis") or {})
            solution = _dataclass_from_dict(Solution, solution_payload)
            solution.status = "pending"
            payloads.append(
                {
                    "observation": observation,
                    "hypothesis": hypothesis,
                    "solution": solution,
                    "reasoning_path": copy.deepcopy(entry.get("reasoning_path") or []),
                    "from_expansion_memory": True,
                }
            )
        return payloads

    def sync_candidates(
        self,
        source_state_id: str,
        candidate_payloads: Iterable[Dict[str, Any]],
    ) -> None:
        state = self._state(source_state_id)
        changed = False
        for payload in candidate_payloads:
            solution = payload["solution"]
            entry = state["solutions"].get(solution.solution_id)
            if not entry:
                continue
            serialized = asdict(solution)
            if entry.get("execution_status") == "pending":
                serialized["status"] = "pending"
            entry["solution"] = serialized
            changed = True
        if changed:
            self._save()

    def mark_completed(
        self,
        source_state_id: str,
        candidate_payloads: Iterable[Dict[str, Any]],
        iteration: int,
        token_usage: Optional[Dict[str, Any]] = None,
        execution_error: Optional[str] = None,
        candidate_checkpoint: Optional[Dict[str, Any]] = None,
    ) -> None:






        with self._lock:
            state = self._state(source_state_id)
            ledger = self.data.setdefault("solution_execution_ledger", [])
            usage_total = (
                copy.deepcopy(token_usage.get("total") or {})
                if isinstance(token_usage, dict)
                else {}
            )
            cumulative_tokens = int(usage_total.get("total_tokens") or 0)
            previous_tokens = int(
                ledger[-1].get("cumulative_tokens") or 0
            ) if ledger else 0
            changed = False
            for payload in candidate_payloads:
                solution = payload["solution"]
                entry = state["solutions"].get(solution.solution_id)
                if not entry or entry.get("execution_status") == "completed":
                    continue
                success = solution.whether_execute_success is True
                entry["solution"] = asdict(solution)
                entry["execution_status"] = "completed"
                entry["executed_iteration"] = iteration
                completion = {
                    "status": "success" if success else "failed",
                    "cumulative_tokens": cumulative_tokens,
                    "solution_token_delta": max(0, cumulative_tokens - previous_tokens),
                    "cumulative_token_usage": copy.deepcopy(usage_total),
                }
                if execution_error:
                    completion["execution_error"] = _trim_text(execution_error, 1000)
                entry["completion"] = completion
                record = {
                    "execution_index": len(ledger) + 1,
                    "solution_id": solution.solution_id,
                    "source_state_id": source_state_id,
                    "iteration": int(iteration),
                    "solution_type": solution.solution_type,
                    "status": completion["status"],
                    "whether_execute_success": success,
                    "search_score": (
                        candidate_checkpoint.get("search_score")
                        if isinstance(candidate_checkpoint, dict)
                        else solution.score
                    ),
                    "solution_score_delta": solution.score,
                    "candidate_checkpoint": copy.deepcopy(candidate_checkpoint or {}),
                    **completion,
                }
                ledger.append(record)
                previous_tokens = cumulative_tokens
                changed = True
            if changed:
                self._save()

    def mark_attempted(
        self,
        source_state_id: str,
        candidate_payloads: Iterable[Dict[str, Any]],
        iteration: int,
    ) -> None:

        self.mark_completed(source_state_id, candidate_payloads, iteration)

    def pending_count(self, source_state_id: str, change_scope: object) -> int:
        return len(self.pending_payloads(source_state_id, change_scope))

    def prompt_history(
        self,
        source_state_id: str,
        per_stage_limit: int | None = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        state = self._state(source_state_id)
        attempts: List[Dict[str, Any]] = []
        for solution_id, entry in sorted(
            state["solutions"].items(),
            key=lambda item: (item[1].get("generated_iteration", 0), item[0]),
        ):
            solution = entry.get("solution") or {}
            observation_entry = state["observations"].get(entry.get("observation_id"), {})
            hypothesis_entry = state["hypotheses"].get(entry.get("hypothesis_id"), {})
            observation = observation_entry.get("observation") or {}
            hypothesis = hypothesis_entry.get("hypothesis") or {}
            support_status = str(hypothesis.get("support_status") or "untested")
            attempts.append(
                {
                    "observation": {
                        "observation_id": entry.get("observation_id"),
                        "pattern": _trim_text(observation.get("description")),
                        "category": (observation.get("metadata") or {}).get("category", []),
                    },
                    "hypothesis": {
                        "hypothesis_id": entry.get("hypothesis_id"),
                        "claim": _trim_text(hypothesis.get("claim")),
                        "hypothesis_type": hypothesis.get("hypothesis_type"),
                        "support_status": support_status,
                        "accepted_for_solution": support_status.lower() != "refuted",
                    },
                    "solution": {
                        "solution_id": solution_id,
                        "type": solution.get("solution_type"),
                        "intervention": _trim_text(solution.get("description")),
                    },
                    "outcome": {"status": _outcome_status(entry, solution)},
                    "generated_iteration": entry.get("generated_iteration"),
                }
            )
        if per_stage_limit is not None:
            attempts = attempts[-max(1, int(per_stage_limit)):]
        return {"prior_attempts_on_current_state": attempts}

    def summary(self, source_state_id: str, change_scope: object) -> Dict[str, Any]:
        state = self._state(source_state_id)
        return {
            "source_state_id": source_state_id,
            "num_historical_observations": len(state["observations"]),
            "num_historical_hypotheses": len(state["hypotheses"]),
            "num_historical_solutions": len(state["solutions"]),
            "num_compatible_pending_solutions": self.pending_count(
                source_state_id, change_scope
            ),
        }
