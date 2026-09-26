from __future__ import annotations

from enum import Enum
from pathlib import Path


MODEL_EDIT_PATHS = frozenset(
    {
        "config.yaml",
        "backends/ml/model.py",
        "backends/dl/model.py",
        "backends/dl/loss.py",
    }
)
FACTOR_EDIT_PATH = "factor.py"


class ChangeScope(str, Enum):


    FACTOR_ONLY = "F"
    MODEL_ONLY = "N"
    MIXED = "M"


_SCOPE_ALIASES = {
    "F": ChangeScope.FACTOR_ONLY,
    "FACTOR": ChangeScope.FACTOR_ONLY,
    "FACTOR_ONLY": ChangeScope.FACTOR_ONLY,
    "TRUE": ChangeScope.FACTOR_ONLY,
    "N": ChangeScope.MODEL_ONLY,
    "MODEL": ChangeScope.MODEL_ONLY,
    "MODEL_ONLY": ChangeScope.MODEL_ONLY,
    "NON_FACTOR": ChangeScope.MODEL_ONLY,
    "FALSE": ChangeScope.MODEL_ONLY,
    "M": ChangeScope.MIXED,
    "MIX": ChangeScope.MIXED,
    "MIXED": ChangeScope.MIXED,
}


def normalize_change_scope(value: object) -> ChangeScope:
    if isinstance(value, ChangeScope):
        return value
    key = str(value or "M").strip().upper().replace("-", "_")
    try:
        return _SCOPE_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            f"Unknown solution_type/change scope {value!r}; expected F, N, or M."
        ) from exc


def allowed_edit_paths(code_dir: str | Path, scope: object) -> set[str]:
    code_root = Path(code_dir)
    normalized = normalize_change_scope(scope)
    factor_available = (code_root / FACTOR_EDIT_PATH).is_file()

    if normalized is ChangeScope.FACTOR_ONLY:
        if not factor_available:
            raise ValueError(
                f"solution_type=F requires {FACTOR_EDIT_PATH}, but it is absent under {code_root}."
            )
        return {FACTOR_EDIT_PATH}
    if normalized is ChangeScope.MODEL_ONLY:
        return set(MODEL_EDIT_PATHS)

    if not factor_available:
        raise ValueError(
            f"solution_type=M requires {FACTOR_EDIT_PATH} in codebase-evolution mode, "
            f"but it is absent under {code_root}."
        )
    return set(MODEL_EDIT_PATHS) | {FACTOR_EDIT_PATH}


def allowed_idea_types(scope: object) -> set[str]:
    normalized = normalize_change_scope(scope)
    if normalized is ChangeScope.FACTOR_ONLY:
        return {"factor"}
    if normalized is ChangeScope.MODEL_ONLY:
        return {"model"}
    return {"factor", "model", "mixed"}


def normalize_idea_type(value: object) -> str:
    key = str(value or "").strip().lower().replace("-", "_")
    if key == "factor":
        return "factor"
    if key in {"mixed", "factor_and_model", "model_and_factor"}:
        return "mixed"
    return "model"


def execution_scope_for_solution_type(value: object) -> ChangeScope:

    key = str(value or "").strip().lower()
    scopes = {
        "factor": ChangeScope.FACTOR_ONLY,
        "model": ChangeScope.MODEL_ONLY,
        "mixed": ChangeScope.MIXED,
    }
    if key not in scopes:
        raise ValueError(f"Unknown solution type {value!r}; expected factor, model, or mixed.")
    return scopes[key]
