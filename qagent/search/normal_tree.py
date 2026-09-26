import json
from typing import Any, Dict, List, Optional

from qagent.llm.state.legacy import FactorSearchState
from qagent.llm.state.models import Hypothesis, Observation, Solution
from qagent.llm.state.workflow import _build_solution_prompt_context
from qagent.execution.edit_scope import (
    MODEL_EDIT_PATHS,
    ChangeScope,
    allowed_idea_types,
    normalize_change_scope,
    normalize_idea_type,
)
from qagent.search.transition_tree import TransitionTree
from qagent.llm.prompts.gen_solution_from_metrics_directly import gen_solution_ideas

PredictionState = FactorSearchState


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _build_direct_solution(
    item: Any,
    *,
    solution_id: str,
    hypothesis_id: str,
    change_scope: object,
    factor_surface: str,
) -> Optional[Solution]:
    scope = normalize_change_scope(change_scope)
    if isinstance(item, str):
        if scope is ChangeScope.MIXED:
            return None
        raw_type = "factor" if scope is ChangeScope.FACTOR_ONLY else "model"
        description = item.strip()
        item = {}
    elif isinstance(item, dict):
        raw_type = normalize_idea_type(item.get("type"))
        description = str(
            item.get("intervention_summary") or item.get("idea_description") or ""
        ).strip()
    else:
        return None

    if not description or raw_type not in allowed_idea_types(scope):
        return None

    factor_intervention: Dict[str, Any] = {}
    model_intervention: Dict[str, Any] = {}
    target_components: List[str] = []
    change_set = _string_list(item.get("change_set"))
    if raw_type == "mixed":
        factor_intervention = item.get("factor_intervention") or {}
        model_intervention = item.get("model_intervention") or {}
        if not isinstance(factor_intervention, dict) or not isinstance(
            model_intervention, dict
        ):
            return None
        factor_changes = _string_list(factor_intervention.get("change_set"))
        model_changes = _string_list(model_intervention.get("change_set"))
        model_targets = _string_list(model_intervention.get("target_components"))
        if (
            not factor_changes
            or not model_changes
            or not model_targets
            or set(model_targets) - set(MODEL_EDIT_PATHS)
        ):
            return None
        factor_intervention = dict(factor_intervention)
        factor_intervention["evolution_surface"] = factor_surface
        change_set = factor_changes + model_changes
        target_components = [factor_surface] + model_targets
    elif raw_type == "factor":
        requested_targets = _string_list(item.get("target_components"))
        if not change_set or (
            requested_targets and set(requested_targets) != {factor_surface}
        ):
            return None
        target_components = [factor_surface]
    else:
        model_targets = _string_list(item.get("target_components"))
        if (
            not change_set
            or not model_targets
            or set(model_targets) - set(MODEL_EDIT_PATHS)
        ):
            return None
        target_components = model_targets

    return Solution(
        solution_id=solution_id,
        hypothesis_id=hypothesis_id,
        solution_type=raw_type,
        change_scope=scope.value,
        description=description,
        mechanism=str(item.get("mechanism", "")).strip(),
        scope_rationale=str(
            item.get("coupling_rationale") or item.get("scope_rationale") or ""
        ).strip(),
        change_set=change_set,
        factor_intervention=factor_intervention,
        model_intervention=model_intervention,
        target_components=target_components,
        expected_metric_effects=_string_list(item.get("expected_metric_effects")),
        implementation_notes=_string_list(item.get("implementation_notes")),
        success_criteria=_string_list(item.get("success_criteria")),
        validation_checks=_string_list(item.get("success_criteria")),
    )


class NormalTree(TransitionTree):





    def _build_direct_solution_candidates(
        self,
        root_state: PredictionState,
    ) -> List[Dict[str, Any]]:
        metrics = root_state.get_metric_schema()
        factor_surface = (
            "factor_base" if getattr(root_state, "factor_base", None) is not None else "factor.py"
        )
        solution_context = _build_solution_prompt_context(
            root_state,
            self.change_scope,
        )

        observation = Observation(
            observation_id=f"O_{root_state.state_id}_001",
            state_id=root_state.state_id,
            description=(
                "Direct metrics context for solution generation and ranking:\n"
                + json.dumps(metrics, ensure_ascii=False, indent=2, default=str)
            ),
            metadata={"generation_mode": "direct_from_metrics"},
        )
        self.register_generated_observations(root_state.state_id, [observation])

        hypothesis = Hypothesis(
            hypothesis_id=f"H_{observation.observation_id}_001",
            observation_id=observation.observation_id,
            claim="Generate solution ideas directly from the current state's metrics.",
            support_status="supported",
        )
        self.register_generated_hypotheses(observation.observation_id, [hypothesis])

        raw_solutions = gen_solution_ideas(
            metrics=metrics,
            solution_context=solution_context,
            llm=self.llm,
            n_solutions=self.n_solutions,
            whether_factor=self.whether_factor,
        )
        if not isinstance(raw_solutions, list):
            return []

        generated_solutions: List[Solution] = []
        for idx, item in enumerate(raw_solutions):
            solution = _build_direct_solution(
                item,
                solution_id=f"S_{hypothesis.hypothesis_id}_{idx + 1:03d}",
                hypothesis_id=hypothesis.hypothesis_id,
                change_scope=self.change_scope,
                factor_surface=factor_surface,
            )
            if solution is not None:
                generated_solutions.append(solution)
        self.register_generated_solutions(hypothesis.hypothesis_id, generated_solutions)

        candidate_payloads: List[Dict[str, Any]] = []
        for solution in generated_solutions:
            candidate_payloads.append(
                self._build_solution_candidate_payload(
                    parent_state=root_state,
                    observation=observation,
                    hypothesis=hypothesis,
                    solution=solution,
                )
            )
        return candidate_payloads

    def run_subtree_from_state(
        self,
        exp_dir: str,
        max_repair_rounds: int = 3,
    ) -> List[PredictionState]:
        root_state = self.root_state
        produced_candidate_states: List[PredictionState] = []
        ranked_solution_payloads = self._build_direct_solution_candidates(root_state)
        selected_solution_payloads = self._rank_solution_candidates(
            parent_state=root_state,
            candidate_payloads=ranked_solution_payloads,
        )

        payloads_with_idx = list(enumerate(selected_solution_payloads))

        def _run(args):
            i, payload = args
            return self._execute_solution_payload(
                payload=payload,
                root_state=root_state,
                exp_dir=exp_dir,
                idx=i,
                max_repair_rounds=max_repair_rounds,
            )

        from concurrent.futures import ThreadPoolExecutor

        n_workers = min(len(payloads_with_idx), self.max_parallel_threads) or 1
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(_run, payloads_with_idx))

        for new_state in results:
            if new_state is not None:
                produced_candidate_states.append(new_state)
        return produced_candidate_states
