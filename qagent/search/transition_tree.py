from typing import Any, Callable, Dict, List, Optional
from dataclasses import asdict

from qagent.llm.state.legacy import FactorSearchState
from qagent.llm.state.models import (
    FactorEntry,
    Hypothesis,
    Observation,
    ReasoningStep,
    RequestedMetricSpec,
    Solution,
)
from qagent.llm.state.workflow import (
    generate_observations_fn,
    generate_hypotheses_fn,
    generate_hypotheses_batch_fn,
    generate_requested_metrics_fn,
    generate_requested_metrics_batch_fn,
    generate_solution_fn,
    generate_solutions_batch_fn,
    prepare_hypothesis_evidence_fn,
    normalize_verdict_decision_mode,
    verdict_hypotheses_fn,
    verdict_hypotheses_batch_fn,
)
from qagent.llm.factors.base import FactorsBase
from qagent.metrics.skill_library import SkillLibrary
from qagent.llm.prompts.gen_factor import gen_factor_dict
from qagent.data.pit import pit_prompt_context
import copy
from qagent.llm.client import LLMError, OpenAILLM
from qagent.llm.token_usage import get_token_usage_summary
import os
import shutil
import traceback
from qagent.search.expansion_memory import StateExpansionMemory
from qagent.llm.proposals.codebase import propose_model_codebase
from qagent.llm.review.judge import rank_solutions
from qagent.execution.edit_scope import normalize_change_scope

PredictionState = FactorSearchState


def is_solution_eligible(support_status: str) -> bool:

    return str(support_status or "").strip().lower() != "refuted"


def build_factor_generation_plan(solution: Solution) -> Dict[str, Any]:

    if solution.factor_intervention:
        factor_plan = solution.factor_intervention
        return {
            "intervention_summary": factor_plan.get("summary") or solution.description,
            "mechanism": factor_plan.get("mechanism") or solution.mechanism,
            "change_set": copy.deepcopy(factor_plan.get("change_set") or []),
        }
    return {
        "intervention_summary": solution.description,
        "mechanism": solution.mechanism,
        "change_set": list(solution.change_set),
    }










class TransitionTree:




















    def __init__(self, root_state: PredictionState,
                 skill_library: Optional[SkillLibrary],
                 factorbase_config: dict,
                 llm: OpenAILLM,
                 dir:str,
                 n_metrics: int = 3,
                 n_observations: int = 5,
                 n_hypotheses: int = 3,
                 n_solutions: int = 3,
                 min_factors: int = 1,
                 max_factors: int = 5,
                 whether_rank: bool = True,
                 whether_include_reasoning_in_rank: bool = True,
                 ranking_max_retries: int = 5,
                 no_verdict: bool = False,
                 no_grounded_verdict: bool = False,
                 no_veridict: Optional[bool] = None,
                 llm_verdict: Optional[bool] = None,
                 requested_metrics_policy: str = "schema_first",
                 verdict_decision_mode: str = "llm",
                 max_parallel_threads: int = 4,
                 change_scope: object = "M",
                 expansion_memory: Optional[StateExpansionMemory] = None,
                 source_state_id: Optional[str] = None,
                 iteration: int = 0,
                 pending_solution_threshold: int = 2,
                 reasoning_history_limit: int = 20,
                 merge: bool = False,
                 search_stop_tokens: int = 0,
                 solution_completed_callback: Optional[
                     Callable[[Dict[str, Any]], None]
                 ] = None):
        self.n_metrics = n_metrics
        self.n_observations = n_observations
        self.n_hypotheses = n_hypotheses
        self.n_solutions = max(1, int(n_solutions))
        self.min_factors = int(min_factors)
        self.max_factors = int(max_factors)
        if self.min_factors <= 0 or self.max_factors <= 0:
            raise ValueError("min_factors and max_factors must be positive")
        if self.min_factors > self.max_factors:
            raise ValueError("min_factors cannot exceed max_factors")
        self.change_scope = normalize_change_scope(change_scope).value
        self.whether_factor = {"F": "true", "N": "false", "M": "mix"}[
            self.change_scope
        ]
        self.whether_rank = bool(whether_rank)
        self.whether_include_reasoning_in_rank = bool(
            whether_include_reasoning_in_rank
        )
        self.ranking_max_retries = max(1, int(ranking_max_retries))
        self.reasoning_history_limit = max(1, int(reasoning_history_limit))
        self.merge = bool(merge)
        self.search_stop_tokens = max(0, int(search_stop_tokens))
        self.solution_completed_callback = solution_completed_callback
        self.token_budget_reached = False
        self.solutions_skipped_due_to_token_budget = 0
        self.root_state = root_state
        self.root_state_id: str = root_state.state_id
        self.skill_library = skill_library
        self.state_nodes: Dict[str, PredictionState] = {
            root_state.state_id: root_state
        }
        self.observation_nodes: Dict[str, Observation] = {}
        self.hypothesis_nodes: Dict[str, Hypothesis] = {}
        self.solution_nodes: Dict[str, Solution] = {}

        self.state_to_observations: Dict[str, List[str]] = {
            root_state.state_id: []
        }
        self.observation_to_hypotheses: Dict[str, List[str]] = {}
        self.hypothesis_to_solutions: Dict[str, List[str]] = {}
        self.solution_to_state: Dict[str, str] = {}
        self.candidate_state_ids: List[str] = []
        self.history: List[str] = []
        if getattr(root_state, "factor_base", None) is not None:
            self.factor_base = copy.deepcopy(root_state.factor_base)
        elif factorbase_config:
            self.factor_base = FactorsBase(**factorbase_config)
        else:
            self.factor_base = None
        self.llm = llm
        self.root_state.llm = llm
        self.dir = dir
        if no_veridict is not None:
            no_verdict = bool(no_verdict) or bool(no_veridict)
        if llm_verdict is not None:
            no_grounded_verdict = bool(no_grounded_verdict) or bool(llm_verdict)
        self.no_verdict = bool(no_verdict)
        self.no_veridict = self.no_verdict
        self.no_grounded_verdict = bool(no_grounded_verdict)
        self.llm_verdict = self.no_grounded_verdict
        self.requested_metrics_policy = self._normalize_requested_metrics_policy(
            requested_metrics_policy
        )
        self.verdict_decision_mode = normalize_verdict_decision_mode(
            verdict_decision_mode
        )
        self.max_parallel_threads = max_parallel_threads
        self.expansion_memory = expansion_memory
        self.source_state_id = source_state_id or root_state.state_id
        self.iteration = int(iteration)
        self.pending_solution_threshold = max(1, int(pending_solution_threshold))
        self.reasoning_skipped_for_backlog = False
        self.pending_solutions_before_reasoning = 0
        self.new_solutions_generated = 0
        self.pending_solutions_after_execution = 0






    def add_state(self, state: PredictionState) -> None:
        self.state_nodes[state.state_id] = state
        self.state_to_observations.setdefault(state.state_id, [])
        self.history.append(f"Added state {state.state_id}")

    def add_observation(self, obs: Observation) -> None:
        self.observation_nodes[obs.observation_id] = obs
        self.state_to_observations.setdefault(obs.state_id, []).append(obs.observation_id)
        self.observation_to_hypotheses.setdefault(obs.observation_id, [])
        state = self.state_nodes.get(obs.state_id)
        if state is not None and obs.observation_id not in state.generated_observation_ids:
            state.generated_observation_ids.append(obs.observation_id)
        self.history.append(f"Added observation {obs.observation_id} under state {obs.state_id}")

    def add_hypothesis(self, hyp: Hypothesis) -> None:
        self.hypothesis_nodes[hyp.hypothesis_id] = hyp
        self.observation_to_hypotheses.setdefault(hyp.observation_id, []).append(hyp.hypothesis_id)
        self.hypothesis_to_solutions.setdefault(hyp.hypothesis_id, [])

        obs = self.observation_nodes[hyp.observation_id]
        if hyp.hypothesis_id not in obs.hypothesis_ids:
            obs.hypothesis_ids.append(hyp.hypothesis_id)

        self.history.append(f"Added hypothesis {hyp.hypothesis_id} under observation {hyp.observation_id}")

    def add_solution(self, sol: Solution) -> None:
        self.solution_nodes[sol.solution_id] = sol
        solution_ids = self.hypothesis_to_solutions.setdefault(sol.hypothesis_id, [])
        if sol.solution_id not in solution_ids:
            solution_ids.append(sol.solution_id)

        hyp = self.hypothesis_nodes[sol.hypothesis_id]
        if sol.solution_id not in hyp.solution_ids:
            hyp.solution_ids.append(sol.solution_id)
        if sol.solution_id not in hyp.remaining_solution_ids:
            hyp.remaining_solution_ids.append(sol.solution_id)

        self.history.append(f"Added solution {sol.solution_id} under hypothesis {sol.hypothesis_id}")

    def _register_restored_solution_payload(self, payload: Dict[str, Any]) -> None:
        observation = payload["observation"]
        hypothesis = payload["hypothesis"]
        solution = payload["solution"]
        if observation.observation_id not in self.observation_nodes:
            self.add_observation(observation)
        if hypothesis.hypothesis_id not in self.hypothesis_nodes:
            self.add_hypothesis(hypothesis)
        if solution.solution_id not in self.solution_nodes:
            self.add_solution(solution)

    def link_solution_to_state(self, solution: Solution, new_state: PredictionState) -> None:
        state_id = new_state.state_id
        solution_id = solution.solution_id
        self.solution_to_state[solution_id] = state_id
        self.solution_nodes[solution_id].resulting_state_id = state_id
        self.history.append(f"Linked solution {solution_id} -> state {state_id}")
        solution.state_id = state_id
        if isinstance(new_state.score, (int, float)) and isinstance(self.root_state.score, (int, float)):
            solution.score = float(new_state.score) - float(self.root_state.score)
        elif isinstance(new_state.score, (int, float)):
            solution.score = float(new_state.score)





    def register_generated_observations(self, state_id: str, generated: List[Observation]) -> None:
        for obs in generated:
            self.add_observation(obs)

    def register_generated_hypotheses(self, observation_id: str, generated: List[Hypothesis]) -> None:
        for hyp in generated:
            self.add_hypothesis(hyp)

    def register_requested_metrics_for_hypothesis(
        self,
        hypothesis_id: str,
    ) -> None:
        self.history.append(f"Registered requested metrics for hypothesis {hypothesis_id}")

    @staticmethod
    def _normalize_requested_metrics_policy(policy: str) -> str:
        normalized = str(policy or "schema_first").strip().lower()
        aliases = {
            "schema-first": "schema_first",
            "schemafirst": "schema_first",
            "auto": "schema_first",
            "on_uncertain": "schema_first",
            "grounded": "always",
            "requested": "always",
            "none": "never",
            "off": "never",
            "false": "never",
        }
        normalized = aliases.get(normalized, normalized)
        if normalized not in {"schema_first", "always", "never"}:
            raise ValueError(
                "requested_metrics_policy must be one of "
                "{'schema_first', 'always', 'never'}."
            )
        return normalized

    def register_generated_solutions(self, hypothesis_id: str, generated: List[Solution]) -> None:
        for sol in generated:
            self.add_solution(sol)





    def set_requested_metric_results(self, hypothesis_id: str, metric_results: Dict[str, Any]) -> None:
        self.hypothesis_nodes[hypothesis_id].requested_metric_results = metric_results
        self.history.append(f"Set requested metric results for hypothesis {hypothesis_id}")

    def verdict_hypothesis(self, hypothesis_id: str, support_status: str) -> None:
        hyp = self.hypothesis_nodes[hypothesis_id]
        hyp.support_status = support_status
        self.history.append(f"Verdicted hypothesis {hypothesis_id} -> {support_status}")

    def update_hypothesis_after_new_state(
        self,
        hypothesis_id: str,
        support_status: str,
        utility_status: str,
    ) -> None:
        hyp = self.hypothesis_nodes[hypothesis_id]
        hyp.support_status = support_status
        hyp.utility_status = utility_status

        if len(hyp.remaining_solution_ids) == 0 and hyp.status == "open":
            hyp.status = "exhausted"

        self.history.append(
            f"Updated hypothesis {hypothesis_id}: support={support_status}, utility={utility_status}"
        )

    def update_observation_status(self, observation_id: str, status: str) -> None:
        obs = self.observation_nodes[observation_id]
        obs.status = status

        if status in {"resolved", "closed", "invalidated"}:
            for hid in obs.hypothesis_ids:
                hyp = self.hypothesis_nodes[hid]
                if hyp.status == "open":
                    hyp.status = "closed"

        self.history.append(f"Updated observation {observation_id} -> {status}")

    def close_observation(self, observation_id: str) -> None:
        self.update_observation_status(observation_id, "closed")

    def _build_reasoning_path_payload(
        self,
        parent_state: PredictionState,
        observation: Observation,
        hypothesis: Hypothesis,
        solution: Optional[Solution] = None,
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for step in getattr(parent_state, "reasoning_steps", []) or []:
            obs = self.get_observation(step.observation_id)
            hyp = self.get_hypothesis(step.hypothesis_id)
            sol = self.get_solution(step.solution_id)
            payload.append(
                {
                    "from_state_id": step.from_state_id,
                    "observation_id": step.observation_id,
                    "observation": getattr(obs, "description", None),
                    "hypothesis_id": step.hypothesis_id,
                    "hypothesis": getattr(hyp, "claim", None),
                    "solution_id": step.solution_id,
                    "solution": getattr(sol, "description", None),
                }
            )
        payload.append(
            {
                "from_state_id": parent_state.state_id,
                "observation_id": observation.observation_id,
                "observation": observation.description,
                "hypothesis_id": hypothesis.hypothesis_id,
                "hypothesis": hypothesis.claim,
                "solution_id": getattr(solution, "solution_id", None),
                "solution": getattr(solution, "description", None),
            }
        )
        return payload

    def _build_solution_candidate_payload(
        self,
        parent_state: PredictionState,
        observation: Observation,
        hypothesis: Hypothesis,
        solution: Solution,
    ) -> Dict[str, Any]:
        reasoning_path = self._build_reasoning_path_payload(
            parent_state=parent_state,
            observation=observation,
            hypothesis=hypothesis,
            solution=solution,
        )
        solution.eval_result.setdefault("solution_selection", {})
        solution.eval_result["solution_selection"]["reasoning_path"] = reasoning_path
        try:
            parent_state.save_reasoning_artifacts(observation, hypothesis, solution)
        except Exception as exc:
            self.history.append(
                f"Failed to persist ranked solution artifacts for {solution.solution_id}: {exc}"
            )
        return {
            "observation": observation,
            "hypothesis": hypothesis,
            "solution": solution,
            "reasoning_path": reasoning_path,
        }

    def _rank_solution_candidates(
        self,
        parent_state: PredictionState,
        candidate_payloads: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        ranked = rank_solutions(
            parent_state=parent_state,
            candidate_payloads=candidate_payloads,
            llm=self.llm,
            whether_rank=self.whether_rank,
            whether_include_reasoning_in_rank=self.whether_include_reasoning_in_rank,
            n_solutions=self.n_solutions,
            ranking_max_retries=self.ranking_max_retries,
        )
        rank_map = {item["solution_id"]: item for item in ranked if isinstance(item, dict)}
        ordered_payloads: List[Dict[str, Any]] = []
        for payload in candidate_payloads:
            solution = payload["solution"]
            ranking = rank_map.get(solution.solution_id, {})
            solution.rank_score = float(ranking.get("score", 0) or 0)
            solution.judge_reasoning = str(ranking.get("reason", "") or "")
            solution.eval_result.setdefault("solution_selection", {})
            solution.eval_result["solution_selection"]["ranking"] = ranking
            ordered_payloads.append(
                {
                    **payload,
                    "ranking": ranking,
                }
            )
        ordered_payloads.sort(
            key=lambda item: (
                int(item.get("ranking", {}).get("rank", 10**9) or 10**9),
                -float(item.get("ranking", {}).get("score", 0) or 0),
            )
        )
        selection_count = min(self.n_solutions, len(ordered_payloads))
        for idx, payload in enumerate(ordered_payloads):
            payload["solution"].eval_result["solution_selection"][
                "selected_for_execution"
            ] = idx < selection_count
            if idx >= selection_count and payload["solution"].status == "pending":
                payload["solution"].status = "skipped"
        return ordered_payloads[:selection_count]





    def get_state(self, state_id: str) -> Optional[PredictionState]:
        return self.state_nodes.get(state_id)

    def get_observation(self, observation_id: str) -> Optional[Observation]:
        return self.observation_nodes.get(observation_id)

    def get_hypothesis(self, hypothesis_id: str) -> Optional[Hypothesis]:
        return self.hypothesis_nodes.get(hypothesis_id)

    def get_solution(self, solution_id: str) -> Optional[Solution]:
        return self.solution_nodes.get(solution_id)

    def get_observations_for_state(self, state_id: str) -> List[Observation]:



        return [
            self.observation_nodes[oid]
            for oid in self.state_to_observations.get(state_id, [])
            if oid in self.observation_nodes
        ]

    def get_hypotheses_for_observation(self, observation_id: str) -> List[Hypothesis]:
        return [
            self.hypothesis_nodes[hid]
            for hid in self.observation_to_hypotheses.get(observation_id, [])
            if hid in self.hypothesis_nodes
        ]

    def get_supported_hypotheses_for_observation(self, observation_id: str) -> List[Hypothesis]:
        return [
            hyp for hyp in self.get_hypotheses_for_observation(observation_id)
            if hyp.status == "open" and hyp.support_status in {"supported", "partially_supported"}
        ]

    def get_solutions_for_hypothesis(self, hypothesis_id: str) -> List[Solution]:
        return [
            self.solution_nodes[sid]
            for sid in self.hypothesis_to_solutions.get(hypothesis_id, [])
            if sid in self.solution_nodes
        ]

    def rank_remaining_solutions_for_hypothesis(
        self,
        hypothesis_id: str,
        ranking_fn: Callable[[Solution], float],
    ) -> List[str]:
        hyp = self.hypothesis_nodes[hypothesis_id]
        remaining = [self.solution_nodes[sid] for sid in hyp.remaining_solution_ids if sid in self.solution_nodes]
        remaining.sort(key=ranking_fn, reverse=True)
        return [sol.solution_id for sol in remaining]

    def get_factor_solutions_under_state(self, state_id: str) -> List[Solution]:
        result = []
        for obs in self.get_observations_for_state(state_id):
            for hyp in self.get_supported_hypotheses_for_observation(obs.observation_id):
                for sid in hyp.remaining_solution_ids:
                    sol = self.solution_nodes[sid]
                    if sol.solution_type == "factor":
                        result.append(sol)
        return result

    def register_candidate_state(self, state_id: str) -> None:
        if state_id not in self.candidate_state_ids:
            self.candidate_state_ids.append(state_id)
        self.history.append(f"Registered candidate state {state_id}")

    def get_candidate_states(self) -> List[PredictionState]:
        return [
            self.state_nodes[sid]
            for sid in self.candidate_state_ids
            if sid in self.state_nodes
        ]





    def get_last_reasoning_step_for_state(self, state_id: str) -> Optional[ReasoningStep]:
        state = self.get_state(state_id)
        if state is None or len(state.reasoning_steps) == 0:
            return None
        return state.reasoning_steps[-1]

    def get_last_observation_for_state(self, state_id: str) -> Optional[Observation]:
        step = self.get_last_reasoning_step_for_state(state_id)
        if step is None:
            return None
        return self.get_observation(step.observation_id)

    def get_last_hypothesis_for_state(self, state_id: str) -> Optional[Hypothesis]:
        step = self.get_last_reasoning_step_for_state(state_id)
        if step is None:
            return None
        return self.get_hypothesis(step.hypothesis_id)

    def get_last_solution_for_state(self, state_id: str) -> Optional[Solution]:
        step = self.get_last_reasoning_step_for_state(state_id)
        if step is None:
            return None
        return self.get_solution(step.solution_id)

    def get_reasoning_history_for_state(self, state_id: str) -> List[ReasoningStep]:
        state = self.get_state(state_id)
        if state is None:
            return []
        return list(state.reasoning_steps)

    def get_observation_history_for_state(self, state_id: str) -> List[Observation]:
        state = self.get_state(state_id)
        if state is None:
            return []

        result = []
        for step in state.reasoning_steps:
            obs = self.get_observation(step.observation_id)
            if obs is not None:
                result.append(obs)
        return result

    def get_reasoning_history_with_context(self, state_id: str) -> List[Dict[str, Any]]:
        state = self.get_state(state_id)
        if state is None:
            return []

        history = []
        for step in state.reasoning_steps:
            history.append({
                "from_state": self.get_state(step.from_state_id),
                "observation": self.get_observation(step.observation_id),
                "hypothesis": self.get_hypothesis(step.hypothesis_id),
                "solution": self.get_solution(step.solution_id),
                "to_state": self.get_state(step.to_state_id) if step.to_state_id else None,
            })
        return history

    def trace_state_lineage(self, state_id: str) -> List[str]:
        state = self.get_state(state_id)
        if state is None:
            return []

        lines = [f"ROOT_STATE={self.root_state_id}"]
        for i, step in enumerate(state.reasoning_steps, start=1):
            lines.append(
                f"[Step {i}] "
                f"from={step.from_state_id} "
                f"obs={step.observation_id} "
                f"hyp={step.hypothesis_id} "
                f"sol={step.solution_id} "
                f"to={step.to_state_id}"
            )
        return lines





    def _execute_solution_payload(
        self,
        payload: Dict[str, Any],
        root_state: PredictionState,
        exp_dir: str,
        idx: int,
        max_repair_rounds: int,
    ) -> Optional[PredictionState]:
        obs: Observation = payload["observation"]
        hyp: Hypothesis = payload["hypothesis"]
        solution: Solution = payload["solution"]
        path = os.path.join(exp_dir, f"S_{root_state.state_id}_{idx:03d}")
        new_state_id = f"S_{root_state.state_id}_{idx:03d}"

        needs_factor = solution.solution_type in {"factor", "mixed"}
        needs_model = solution.solution_type in {"model", "mixed"}
        if not needs_factor and not needs_model:
            raise ValueError(f"Unsupported solution type: {solution.solution_type!r}")

        candidate_factor_base = copy.deepcopy(root_state.factor_base)
        new_active_factors = copy.deepcopy(root_state.active_factors)
        child_code_path = root_state.code_path
        child_config_path = root_state.config_path

        def fail_candidate(
            error_text: str,
            *,
            code_path: Optional[str] = None,
            config_path: Optional[str] = None,
        ) -> None:
            solution.status = "failed"
            solution.whether_execute_success = False
            solution.score = None
            failed_state = self._build_failed_state(
                parent_state=root_state,
                state_id=new_state_id,
                save_path=path,
                code_path=code_path or root_state.code_path,
                config_path=config_path or root_state.config_path,
                protocol_config=root_state.protocol_config,
                candidate_factor_base=candidate_factor_base,
                active_factors=new_active_factors,
                via_solution_id=solution.solution_id,
                via_observation_id=obs.observation_id,
                via_hypothesis_id=hyp.hypothesis_id,
                error_text=error_text,
            )
            self.link_solution_to_state(solution, failed_state)
            failed_state.save_state_artifacts()
            failed_state.save_reasoning_artifacts(obs, hyp, solution)

        accepted_factors: List[Dict[str, Any]] = []
        factor_feedback: Dict[str, Any] = {}
        factor_branch_error: Optional[str] = None

        def compact_factor_feedback() -> List[Dict[str, Any]]:
            return [
                {
                    "name": name,
                    "feedback": info.get("feedback"),
                    "ic": info.get("ic"),
                }
                for name, info in factor_feedback.items()
                if isinstance(info, dict)
            ]

        if needs_factor:
            if self.factor_base is None:
                raise RuntimeError(
                    "Factor or mixed solution requested but factor_base is not initialized."
                )
            factor_generation_plan = build_factor_generation_plan(solution)
            factor_dict = gen_factor_dict(
                root_state.active_factors,
                factor_generation_plan,
                llm=self.llm,
                min_factors=self.min_factors,
                max_factors=self.max_factors,
                available_columns=list(self.factor_base.raw_df.columns),
                factor_label_lag=self.factor_base.factor_label_lag,
                universe_context=pit_prompt_context(
                    (root_state.protocol_config or {}).get("dataset") or {}
                ),
            )
            if not isinstance(factor_dict, dict) or not factor_dict:
                factor_branch_error = (
                    "gen_factor_dict returned invalid factor_dict for intervention: "
                    f"{solution.solution_id}"
                )
            else:
                candidate_factor_base = copy.deepcopy(self.factor_base)
                try:
                    generated_feedback = candidate_factor_base.generate_factors(
                        factor_dict
                    )
                except Exception as exc:
                    factor_branch_error = (
                        f"Factor generation failed.\n{type(exc).__name__}: {exc}"
                    )
                else:
                    if isinstance(generated_feedback, dict):
                        factor_feedback = generated_feedback
                    else:
                        factor_branch_error = (
                            "Factor generation returned invalid feedback for intervention: "
                            f"{solution.solution_id}"
                        )
                if factor_feedback:
                    solution.eval_result["factor_generation"] = copy.deepcopy(
                        factor_feedback
                    )
                    for info_dict in factor_feedback.values():
                        if (
                            isinstance(info_dict, dict)
                            and info_dict.get("feedback") == "accepted"
                        ):
                            accepted_factors.append(copy.deepcopy(info_dict))

            if accepted_factors:
                new_active_factors = root_state.active_factors + accepted_factors
                candidate_factor_base.init_from_batch(new_active_factors)
                solution.eval_result["factor_branch"] = {
                    "status": (
                        "accepted"
                        if len(accepted_factors) == len(factor_feedback)
                        else "partially_accepted"
                    ),
                    "accepted_count": len(accepted_factors),
                    "proposed_count": len(factor_feedback),
                    "model_fallback": False,
                }
            elif needs_model:


                candidate_factor_base = copy.deepcopy(root_state.factor_base)
                new_active_factors = copy.deepcopy(root_state.active_factors)
                fallback_reason = factor_branch_error or (
                    "No factors were accepted. factor_feedback="
                    f"{compact_factor_feedback()}"
                )
                solution.eval_result["factor_branch"] = {
                    "status": "failed" if factor_branch_error else "rejected",
                    "accepted_count": 0,
                    "proposed_count": len(factor_feedback),
                    "model_fallback": True,
                    "reason": fallback_reason,
                }
                solution.eval_result["execution_mode"] = "model_only_fallback"
            else:
                fail_candidate(
                    factor_branch_error
                    or "No factors were accepted. factor_feedback="
                    f"{compact_factor_feedback()}"
                )
                return None

        if "execution_mode" not in solution.eval_result:
            if needs_factor and needs_model:
                solution.eval_result["execution_mode"] = "mixed"
            elif needs_factor:
                solution.eval_result["execution_mode"] = "factor_only"
            else:
                solution.eval_result["execution_mode"] = "model_only"

        if needs_model:
            accepted_factor_context = [
                {
                    key: factor.get(key)
                    for key in (
                        "name",
                        "idea",
                        "ic",
                        "cluster_id",
                        "factor_sign",
                        "factor_label_lag",
                    )
                    if factor.get(key) is not None
                }
                for factor in accepted_factors
            ]
            model_targets = (
                list(solution.model_intervention.get("target_components", []))
                if solution.solution_type == "mixed"
                else list(solution.target_components)
            )
            primary_intervention = (
                solution.model_intervention.get("summary")
                if solution.solution_type == "mixed"
                else solution.description
            )
            factor_feedback_context = compact_factor_feedback()
            mixed_factor_fallback = (
                solution.solution_type == "mixed" and not accepted_factors
            )
            try:
                model_result = propose_model_codebase(
                    parent_code_dir=root_state.code_path,
                    run_dir=path,
                    llm=self.llm,
                    protocol_config=copy.deepcopy(root_state.protocol_config),
                    proposal_context={
                        "primary_intervention": primary_intervention,
                        "change_scope": "N",
                        "implementation_guidance": (
                            (
                                "The mixed factor branch produced no accepted factors. "
                                "Implement the model_intervention as a standalone fallback "
                                "against the current accepted inputs. Do not reference, add, "
                                "or assume availability of rejected factor names. Preserve "
                                "the model-side mechanism without changing feature "
                                "construction or data infrastructure."
                                if mixed_factor_fallback
                                else "Implement only the model side of this intervention. "
                                "The factor side has already been generated and validated; "
                                "make the model changes depend on the accepted factor family "
                                "without modifying data infrastructure."
                            )
                            if solution.solution_type == "mixed"
                            else "Implement the complete model intervention without changing "
                            "feature construction or data infrastructure."
                        ),
                        "observation": {
                            "observation_id": obs.observation_id,
                            "description": obs.description,
                            "evidence": (obs.metadata or {}).get("evidence", []),
                        },
                        "hypothesis": {
                            "hypothesis_id": hyp.hypothesis_id,
                            "claim": hyp.claim,
                            "mechanism": hyp.mechanism,
                            "evidence_bundle": hyp.evidence_bundle,
                            "verdict_details": hyp.verdict_details,
                        },
                        "solution_spec": {
                            "solution_id": solution.solution_id,
                            "solution_type": solution.solution_type,
                            "intervention_summary": solution.description,
                            "mechanism": solution.mechanism,
                            "scope_rationale": solution.scope_rationale,
                            "change_set": solution.change_set,
                            "factor_intervention": solution.factor_intervention,
                            "model_intervention": solution.model_intervention,
                            "accepted_factors": accepted_factor_context,
                            "factor_branch": copy.deepcopy(
                                solution.eval_result.get("factor_branch") or {}
                            ),
                            "factor_feedback": factor_feedback_context,
                            "target_components": solution.target_components,
                            "expected_metric_effects": solution.expected_metric_effects,
                            "implementation_notes": solution.implementation_notes,
                            "success_criteria": solution.success_criteria,
                        },
                        "dataset_contract": pit_prompt_context(
                            (root_state.protocol_config or {}).get("dataset") or {}
                        ),
                    },
                    focus_files=model_targets,
                    run_full_after_debug=False,
                    max_repair_rounds=max_repair_rounds,
                    change_scope="N",
                    editable_paths=model_targets,
                    required_edit_paths=model_targets,
                )
            except LLMError:
                raise
            except Exception as exc:
                fail_candidate(
                    f"Model proposal failed.\n{type(exc).__name__}: {exc}"
                )
                return None
            child_code_path = model_result["working_code_dir"]
            child_config_path = os.path.join(child_code_path, "config.yaml")
        else:
            child_code_path, child_config_path = self._copy_parent_codebase(
                parent_code_path=root_state.code_path,
                parent_config_path=root_state.config_path,
                child_save_path=path,
            )

        solution.status = "accepted"

        new_state = PredictionState(
            state_id=new_state_id,
            save_path=path,
            code_path=child_code_path,
            config_path=child_config_path,
            protocol_config=copy.deepcopy(root_state.protocol_config),
            metric_schema_config=copy.deepcopy(root_state.metric_schema_config),
            active_factors=new_active_factors,
            factor_base=candidate_factor_base,
            parent_state_id=root_state.state_id,
            reasoning_steps=root_state.reasoning_steps,
            llm=self.llm,
        )
        new_state.parent_state = root_state
        result = new_state.execute_running()
        if result is None:
            solution.status = "failed"
            solution.whether_execute_success = False
            new_state.whether_execute_success = False
            execute_error_path = os.path.join(path, "execute_error.log")
            if os.path.exists(execute_error_path):
                with open(execute_error_path, "r", encoding="utf-8") as f:
                    new_state.execution_error = f.read()
            new_state.score = None
            solution.score = None
            self._attach_new_state_from_parent(
                parent_state=root_state,
                new_state=new_state,
                via_solution_id=solution.solution_id,
                via_observation_id=obs.observation_id,
                via_hypothesis_id=hyp.hypothesis_id,
            )
            self.link_solution_to_state(solution, new_state)
            new_state.save_state_artifacts()
            new_state.save_reasoning_artifacts(obs, hyp, solution)
            return None

        solution.whether_execute_success = True
        new_state.whether_execute_success = True
        self._attach_new_state_from_parent(
            parent_state=root_state,
            new_state=new_state,
            via_solution_id=solution.solution_id,
            via_observation_id=obs.observation_id,
            via_hypothesis_id=hyp.hypothesis_id,
        )
        self.link_solution_to_state(solution, new_state)
        self.register_candidate_state(new_state.state_id)
        new_state.save_state_artifacts()
        new_state.save_reasoning_artifacts(obs, hyp, solution)
        new_state.__dict__.pop("input_df", None)
        new_state.__dict__.pop("prediction_df", None)
        new_state.__dict__.pop("analysis_data", None)
        return new_state

    def _generate_reasoning_candidates(
        self,
        root_state: PredictionState,
        prior_reasoning_history: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if self.merge:
            return self._generate_merged_reasoning_candidates(
                root_state=root_state,
                prior_reasoning_history=prior_reasoning_history,
            )

        root_state_id = root_state.state_id
        candidate_payloads: List[Dict[str, Any]] = []
        previous_observations = self.get_observation_history_for_state(root_state_id)
        observations = generate_observations_fn(
            root_state,
            self.llm,
            previous_observations=previous_observations,
            n_observations=self.n_observations,
            prior_reasoning_history=prior_reasoning_history,
        )
        self.register_generated_observations(root_state_id, observations)

        for obs in observations:
            hypotheses = generate_hypotheses_fn(
                root_state,
                obs,
                self.llm,
                n_hypotheses=self.n_hypotheses,
                prior_reasoning_history=prior_reasoning_history,
            )
            self.register_generated_hypotheses(obs.observation_id, hypotheses)
            obs_hypotheses = self.get_hypotheses_for_observation(obs.observation_id)
            if self.no_verdict:
                for hyp in obs_hypotheses:
                    hyp.requested_metrics = []
                    hyp.evidence_plan = {}
                    hyp.evidence_bundle = {}
                    hyp.support_status = "supported"
                    hyp.reasoning = "Hypothesis verdict skipped by no_verdict=True."
                    self.register_requested_metrics_for_hypothesis(hyp.hypothesis_id)
                    self.verdict_hypothesis(hyp.hypothesis_id, "supported")
            else:
                for hyp in obs_hypotheses:
                    prepare_hypothesis_evidence_fn(root_state, obs, hyp)

                force_metric_plan = self.requested_metrics_policy == "always"
                needs_metric_plan = force_metric_plan or any(
                    hyp.evidence_plan.get("requires_metric_planning", False)
                    for hyp in obs_hypotheses
                )
                should_plan_metrics = (
                    not self.no_grounded_verdict
                    and self.requested_metrics_policy != "never"
                    and self.n_metrics > 0
                    and needs_metric_plan
                )
                if should_plan_metrics:
                    if self.skill_library is None:
                        raise RuntimeError(
                            "SkillLibrary is required when requested metrics are enabled."
                        )
                    generate_requested_metrics_fn(
                        root_state,
                        obs,
                        obs_hypotheses,
                        self.llm,
                        skill_library=self.skill_library,
                        n_metrics=self.n_metrics,
                        date_ranges=root_state.split_date_dict,
                        force_plan=force_metric_plan,
                    )
                elif self.requested_metrics_policy == "schema_first" and not needs_metric_plan:
                    self.history.append(
                        f"Skipped Metric Planning for observation {obs.observation_id}: "
                        "all criteria are covered by existing schema evidence."
                    )

                for hyp in obs_hypotheses:
                    self.register_requested_metrics_for_hypothesis(hyp.hypothesis_id)
                statuses = verdict_hypotheses_fn(
                    root_state,
                    obs,
                    obs_hypotheses,
                    llm=self.llm,
                    decision_mode=self.verdict_decision_mode,
                )
                for hyp in obs_hypotheses:
                    support_status = statuses.get(hyp.hypothesis_id, "uncertain")
                    if self.no_grounded_verdict:
                        hyp.reasoning = "[schema_only:no_grounded_verdict] " + hyp.reasoning
                    elif self.requested_metrics_policy == "never":
                        hyp.reasoning = (
                            "[schema_only:requested_metrics_policy=never] " + hyp.reasoning
                        )
                    self.verdict_hypothesis(hyp.hypothesis_id, support_status)

            for hyp in obs_hypotheses:
                if not is_solution_eligible(hyp.support_status):
                    continue
                solution = generate_solution_fn(
                    root_state,
                    obs,
                    hyp,
                    self.llm,
                    change_scope=self.change_scope,
                    prior_reasoning_history=prior_reasoning_history,
                )
                if solution is None:
                    self.history.append(
                        f"Abstained from intervention for hypothesis {hyp.hypothesis_id}"
                    )
                    continue
                self.add_solution(solution)
                candidate_payloads.append(
                    self._build_solution_candidate_payload(
                        parent_state=root_state,
                        observation=obs,
                        hypothesis=hyp,
                        solution=solution,
                    )
                )
        return candidate_payloads

    def _generate_merged_reasoning_candidates(
        self,
        root_state: PredictionState,
        prior_reasoning_history: Dict[str, Any],
    ) -> List[Dict[str, Any]]:

        root_state_id = root_state.state_id
        previous_observations = self.get_observation_history_for_state(root_state_id)
        observations = generate_observations_fn(
            root_state,
            self.llm,
            previous_observations=previous_observations,
            n_observations=self.n_observations,
            prior_reasoning_history=prior_reasoning_history,
        )
        self.register_generated_observations(root_state_id, observations)

        generated_hypotheses = generate_hypotheses_batch_fn(
            root_state,
            observations,
            self.llm,
            n_hypotheses=self.n_hypotheses,
            prior_reasoning_history=prior_reasoning_history,
        )
        observation_hypotheses: List[tuple[Observation, List[Hypothesis]]] = []
        for obs in observations:
            self.register_generated_hypotheses(
                obs.observation_id,
                generated_hypotheses.get(obs.observation_id, []),
            )
            observation_hypotheses.append(
                (obs, self.get_hypotheses_for_observation(obs.observation_id))
            )

        if self.no_verdict:
            for _, hypotheses in observation_hypotheses:
                for hyp in hypotheses:
                    hyp.requested_metrics = []
                    hyp.evidence_plan = {}
                    hyp.evidence_bundle = {}
                    hyp.support_status = "supported"
                    hyp.reasoning = "Hypothesis verdict skipped by no_verdict=True."
                    self.register_requested_metrics_for_hypothesis(hyp.hypothesis_id)
                    self.verdict_hypothesis(hyp.hypothesis_id, "supported")
        else:
            for obs, hypotheses in observation_hypotheses:
                for hyp in hypotheses:
                    prepare_hypothesis_evidence_fn(root_state, obs, hyp)

            force_metric_plan = self.requested_metrics_policy == "always"
            needs_metric_plan = force_metric_plan or any(
                hyp.evidence_plan.get("requires_metric_planning", False)
                for _, hypotheses in observation_hypotheses
                for hyp in hypotheses
            )
            should_plan_metrics = (
                not self.no_grounded_verdict
                and self.requested_metrics_policy != "never"
                and self.n_metrics > 0
                and needs_metric_plan
            )
            if should_plan_metrics:
                if self.skill_library is None:
                    raise RuntimeError(
                        "SkillLibrary is required when requested metrics are enabled."
                    )
                generate_requested_metrics_batch_fn(
                    root_state,
                    observation_hypotheses,
                    self.llm,
                    skill_library=self.skill_library,
                    n_metrics=self.n_metrics,
                    date_ranges=root_state.split_date_dict,
                    force_plan=force_metric_plan,
                )
            elif self.requested_metrics_policy == "schema_first" and not needs_metric_plan:
                self.history.append(
                    "Skipped merged Metric Planning: all criteria are covered by "
                    "existing schema evidence."
                )

            for _, hypotheses in observation_hypotheses:
                for hyp in hypotheses:
                    self.register_requested_metrics_for_hypothesis(hyp.hypothesis_id)
            statuses = verdict_hypotheses_batch_fn(
                root_state,
                observation_hypotheses,
                llm=self.llm,
                decision_mode=self.verdict_decision_mode,
            )
            for _, hypotheses in observation_hypotheses:
                for hyp in hypotheses:
                    support_status = statuses.get(hyp.hypothesis_id, "uncertain")
                    if self.no_grounded_verdict:
                        hyp.reasoning = "[schema_only:no_grounded_verdict] " + hyp.reasoning
                    elif self.requested_metrics_policy == "never":
                        hyp.reasoning = (
                            "[schema_only:requested_metrics_policy=never] " + hyp.reasoning
                        )
                    self.verdict_hypothesis(hyp.hypothesis_id, support_status)

        solution_tasks: List[tuple[Observation, Hypothesis]] = []
        for obs, hypotheses in observation_hypotheses:
            for hyp in hypotheses:
                if not is_solution_eligible(hyp.support_status):
                    continue
                solution_tasks.append((obs, hyp))

        generated_solutions = generate_solutions_batch_fn(
            root_state,
            solution_tasks,
            self.llm,
            change_scope=self.change_scope,
            prior_reasoning_history=prior_reasoning_history,
        )
        candidate_payloads: List[Dict[str, Any]] = []
        for obs, hyp in solution_tasks:
            solution = generated_solutions.get(hyp.hypothesis_id)
            if solution is None:
                self.history.append(
                    f"Abstained from intervention for hypothesis {hyp.hypothesis_id}"
                )
                continue
            self.add_solution(solution)
            candidate_payloads.append(
                self._build_solution_candidate_payload(
                    parent_state=root_state,
                    observation=obs,
                    hypothesis=hyp,
                    solution=solution,
                )
            )
        return candidate_payloads

    def run_subtree_from_state(
        self,
        exp_dir: str,
        max_repair_rounds: int = 3,
    ) -> List[PredictionState]:






        root_state_id = self.root_state_id
        root_state = self.root_state
        produced_candidate_states: List[PredictionState] = []
        ranked_solution_payloads: List[Dict[str, Any]] = []
        prior_reasoning_history: Dict[str, Any] = {}
        if self.expansion_memory is not None:
            prior_reasoning_history = self.expansion_memory.prompt_history(
                self.source_state_id,
                per_stage_limit=self.reasoning_history_limit,
            )
            restored_payloads = self.expansion_memory.pending_payloads(
                self.source_state_id,
                self.change_scope,
            )
            for payload in restored_payloads:
                self._register_restored_solution_payload(payload)
            ranked_solution_payloads.extend(restored_payloads)

        self.pending_solutions_before_reasoning = len(ranked_solution_payloads)
        should_generate_reasoning = (
            self.pending_solutions_before_reasoning < self.pending_solution_threshold
        )
        if should_generate_reasoning:
            generated_payloads = self._generate_reasoning_candidates(
                root_state=root_state,
                prior_reasoning_history=prior_reasoning_history,
            )
            self.new_solutions_generated = len(generated_payloads)
            ranked_solution_payloads.extend(generated_payloads)
            if self.expansion_memory is not None:
                current_observations = self.get_observations_for_state(root_state_id)
                current_hypotheses = [
                    hypothesis
                    for observation in current_observations
                    for hypothesis in self.get_hypotheses_for_observation(
                        observation.observation_id
                    )
                ]
                self.expansion_memory.record_reasoning(
                    source_state_id=self.source_state_id,
                    observations=current_observations,
                    hypotheses=current_hypotheses,
                    candidate_payloads=generated_payloads,
                    iteration=self.iteration,
                )
        else:
            self.reasoning_skipped_for_backlog = True
            self.history.append(
                "Skipped observation/hypothesis/metric/verdict/solution reasoning for "
                f"source state {self.source_state_id}: "
                f"{self.pending_solutions_before_reasoning} compatible pending solutions "
                f">= threshold {self.pending_solution_threshold}."
            )

        idx = 0
        selected_solution_payloads = self._rank_solution_candidates(
            parent_state=root_state,
            candidate_payloads=ranked_solution_payloads,
        )
        if self.expansion_memory is not None:
            selected_solution_ids = {
                payload["solution"].solution_id
                for payload in selected_solution_payloads
            }
            for payload in ranked_solution_payloads:
                solution = payload["solution"]
                if (
                    solution.solution_id not in selected_solution_ids
                    and solution.status == "skipped"
                ):
                    solution.status = "pending"
            self.expansion_memory.sync_candidates(
                self.source_state_id,
                ranked_solution_payloads,
            )




        payloads_with_idx = list(enumerate(selected_solution_payloads, start=idx))
        idx += len(selected_solution_payloads)

        def _run(args):
            i, payload = args
            execution_error = None
            try:
                return self._execute_solution_payload(
                    payload=payload,
                    root_state=root_state,
                    exp_dir=exp_dir,
                    idx=i,
                    max_repair_rounds=max_repair_rounds,
                )
            except Exception as exc:
                solution = payload["solution"]
                solution.status = "failed"
                solution.whether_execute_success = False
                solution.score = None
                execution_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                token_usage = get_token_usage_summary()
                if self.expansion_memory is not None:
                    solution = payload["solution"]
                    candidate_state = self.state_nodes.get(solution.state_id or "")
                    candidate_checkpoint = {}
                    if candidate_state is not None:
                        candidate_checkpoint = {
                            "state_id": candidate_state.state_id,
                            "search_score": candidate_state.score,
                            "save_path": candidate_state.save_path,
                            "fit_dir": getattr(candidate_state, "prediction_path", None),
                            "code_path": candidate_state.code_path,
                            "config_path": candidate_state.config_path,
                        }
                    self.expansion_memory.mark_completed(
                        self.source_state_id,
                        [payload],
                        self.iteration,
                        token_usage=token_usage,
                        execution_error=execution_error,
                        candidate_checkpoint=candidate_checkpoint,
                    )
                if self.solution_completed_callback is not None:
                    solution = payload["solution"]
                    self.solution_completed_callback(
                        {
                            "source_state_id": self.source_state_id,
                            "iteration": self.iteration,
                            "solution": solution,
                            "candidate_state": self.state_nodes.get(
                                solution.state_id or ""
                            ),
                            "execution_error": execution_error,
                            "token_usage": token_usage,
                        }
                    )

        results = []
        if self.search_stop_tokens > 0 or self.solution_completed_callback is not None:



            for payload_with_idx in payloads_with_idx:
                results.append(_run(payload_with_idx))
                current_tokens = int(
                    (get_token_usage_summary().get("total") or {}).get("total_tokens") or 0
                )
                if current_tokens >= self.search_stop_tokens:
                    self.token_budget_reached = True
                    self.solutions_skipped_due_to_token_budget = (
                        len(payloads_with_idx) - len(results)
                    )
                    self.history.append(
                        f"Stopped solution execution at {current_tokens} cumulative tokens "
                        f"(budget={self.search_stop_tokens})."
                    )
                    break
        else:
            from concurrent.futures import ThreadPoolExecutor

            n_workers = min(len(payloads_with_idx), self.max_parallel_threads) or 1
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                results = list(executor.map(_run, payloads_with_idx))

        for new_state in results:
            if new_state is not None:
                produced_candidate_states.append(new_state)
        if self.expansion_memory is not None:
            self.pending_solutions_after_execution = self.expansion_memory.pending_count(
                self.source_state_id,
                self.change_scope,
            )
        return produced_candidate_states





    def _copy_parent_codebase(
        self,
        parent_code_path: str,
        parent_config_path: str,
        child_save_path: str,
    ) -> tuple[str, str]:



        code_dir_name = os.path.basename(os.path.normpath(parent_code_path)) or "experiment"
        child_code_path = os.path.join(child_save_path, code_dir_name)
        shutil.copytree(parent_code_path, child_code_path, dirs_exist_ok=True)

        child_config_path = os.path.join(
            child_code_path,
            os.path.basename(parent_config_path),
        )
        if parent_config_path.startswith(parent_code_path + os.sep):
            relative_config_path = os.path.relpath(parent_config_path, parent_code_path)
            child_config_path = os.path.join(child_code_path, relative_config_path)

        return child_code_path, child_config_path

    def _build_failed_state(
        self,
        parent_state: PredictionState,
        state_id: str,
        save_path: str,
        code_path: str,
        config_path: str,
        protocol_config: Dict[str, Any],
        candidate_factor_base: FactorsBase,
        active_factors: List[Dict[str, Any]],
        via_solution_id: Optional[str],
        via_observation_id: Optional[str],
        via_hypothesis_id: Optional[str],
        error_text: str,
    ) -> PredictionState:
        failed_state = PredictionState(
            state_id=state_id,
            save_path=save_path,
            code_path=code_path,
            config_path=config_path,
            protocol_config=copy.deepcopy(protocol_config),
            metric_schema_config=copy.deepcopy(parent_state.metric_schema_config),
            active_factors=copy.deepcopy(active_factors),
            factor_base=candidate_factor_base,
            parent_state_id=parent_state.state_id,
            reasoning_steps=parent_state.reasoning_steps,
            llm=self.llm,
        )
        failed_state.status = "discarded"
        failed_state.whether_execute_success = False
        failed_state.execution_error = error_text
        failed_state.score = None
        self._attach_new_state_from_parent(
            parent_state=parent_state,
            new_state=failed_state,
            via_solution_id=via_solution_id,
            via_observation_id=via_observation_id,
            via_hypothesis_id=via_hypothesis_id,
        )
        return failed_state

    def _attach_new_state_from_parent(
        self,
        parent_state: PredictionState,
        new_state: PredictionState,
        via_solution_id: Optional[str],
        via_observation_id: Optional[str],
        via_hypothesis_id: Optional[str],
    ) -> None:







        new_state.parent_state_id = parent_state.state_id
        new_state.parent_solution_id = via_solution_id
        new_state.parent_state = parent_state
        new_state.reasoning_steps = list(parent_state.reasoning_steps)

        if (
            via_observation_id is not None
            and via_hypothesis_id is not None
            and via_solution_id is not None
        ):
            new_state.reasoning_steps.append(
                ReasoningStep(
                    from_state_id=parent_state.state_id,
                    observation_id=via_observation_id,
                    hypothesis_id=via_hypothesis_id,
                    solution_id=via_solution_id,
                    to_state_id=new_state.state_id,
                )
            )
        self.add_state(new_state)





    def summarize(self) -> Dict[str, Any]:
        summary = {
            "root_state_id": self.root_state_id,
            "source_state_id": self.source_state_id,
            "num_states": len(self.state_nodes),
            "num_observations": len(self.observation_nodes),
            "num_hypotheses": len(self.hypothesis_nodes),
            "num_solutions": len(self.solution_nodes),
            "num_candidate_states": len(self.candidate_state_ids),
            "pending_solution_threshold": self.pending_solution_threshold,
            "pending_solutions_before_reasoning": self.pending_solutions_before_reasoning,
            "new_solutions_generated": self.new_solutions_generated,
            "reasoning_skipped_for_backlog": self.reasoning_skipped_for_backlog,
            "pending_solutions_after_execution": self.pending_solutions_after_execution,
            "search_stop_tokens": self.search_stop_tokens,
            "token_budget_reached": self.token_budget_reached,
            "solutions_skipped_due_to_token_budget": self.solutions_skipped_due_to_token_budget,
        }
        if self.expansion_memory is not None:
            summary["expansion_memory"] = self.expansion_memory.summary(
                self.source_state_id,
                self.change_scope,
            )
        return summary

    def dump_history(self) -> List[str]:
        return list(self.history)

    def dump_diagnostics(self) -> Dict[str, Any]:
        return {
            "observations": [
                asdict(self.observation_nodes[key])
                for key in sorted(self.observation_nodes)
            ],
            "hypotheses": [
                asdict(self.hypothesis_nodes[key])
                for key in sorted(self.hypothesis_nodes)
            ],
            "solutions": [
                asdict(self.solution_nodes[key])
                for key in sorted(self.solution_nodes)
            ],
            "expansion": {
                "source_state_id": self.source_state_id,
                "pending_solution_threshold": self.pending_solution_threshold,
                "pending_solutions_before_reasoning": self.pending_solutions_before_reasoning,
                "new_solutions_generated": self.new_solutions_generated,
                "reasoning_skipped_for_backlog": self.reasoning_skipped_for_backlog,
                "pending_solutions_after_execution": self.pending_solutions_after_execution,
                "search_stop_tokens": self.search_stop_tokens,
                "token_budget_reached": self.token_budget_reached,
                "solutions_skipped_due_to_token_budget": self.solutions_skipped_due_to_token_budget,
            },
        }
