import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from qagent.llm.client import OpenAILLM, get_llm, get_llm_response
from qagent.execution.sandbox import execute_proposed_experiment_in_sandbox
from qagent.execution.edit_scope import allowed_edit_paths, normalize_change_scope


SYSTEM_MESSAGE = """
You are a senior ML engineer editing a Python experiment codebase.

Your job is to modify the provided codebase so it implements the requested experiment improvement.

Hard requirements:
- Return valid JSON only. No markdown fences.
- Make the smallest coherent set of changes needed.
- Preserve stable interfaces unless the task truly requires a coordinated change.
- Do not hardcode sandbox-only debug logic into production files.
- Do not rewrite unrelated files.
- Do not change dataset paths just for debugging; sandbox config rewriting is handled outside the codebase.
- Prefer editing existing files over inventing new abstractions unless the new file is clearly necessary.
- Treat the provided intervention plan as the primary implementation guidance for this edit attempt.
- Translate its complete change set into concrete code or config changes inside the editable files, instead of ignoring it or replacing it with a generic alternative.
- If the intervention is about codebase-level improvement, implement that direction directly rather than falling back to factor-base-only wording.
- You may edit only the relative paths explicitly listed in the user prompt.
- Any edit outside that allowlist is invalid and will be treated as a failed attempt.
- Every required edit file listed in the user prompt must have an actual content diff
  in the final candidate. A no-op rewrite does not satisfy this requirement.
- If `factor.py` is listed as editable, it is the only feature-engineering surface.
  Keep it strictly point-in-time: no negative shifts, no centered windows, no
  backward fills, no global future-dependent aggregations, and preserve the
  exact input index.

Return a JSON object with this exact schema:
{
  "summary": "<short summary>",
  "rationale": ["<why these edits help>", "<optional second reason>"],
  "edits": [
    {
      "path": "<relative path inside parent_code_dir>",
      "action": "update" | "create" | "delete",
      "content": "<full file content for create/update; omit for delete>",
      "reason": "<why this file changed>"
    }
  ],
  "checks_focus": [
    "<specific thing to validate after editing>"
  ]
}
"""


USER_TEMPLATE = """
Task Description
- Your job is to improve the current experiment codebase according to the provided guidance.
- The "Primary Intervention Plan" below is the main guidance you should implement.
- The primary objective is to improve validation-set IC performance
- You must keep the code runnable after your changes.
- Your changes must pass static checks and the smoke run.
- Prefer the smallest coherent change that is likely to improve validation performance.
- Do not modify stable infrastructure or unrelated files.
- You may only edit the explicitly allowed files listed below.

Primary Intervention Plan
{intervention_plan}

Implementation Guidance
{implementation_guidance}

Evidence Context
{evidence_context}


Initial Code

Config ({config_relpath}):
```yaml
{config_content}
```

Codebase Tree:
{codebase_tree}

Codebase Snapshot:
{codebase_files}

Debug History
{debug_history}


Editing rules:
- `edits[].path` must stay inside parent_code_dir.
- `edits[].path` must also be one of the explicitly allowed editable files.
- For `update` and `create`, return the complete new file content.
- Keep the code runnable after the edits.
- If the config must change permanently, edit the provided config file directly instead of inventing a new persistent config name.
- Focus on the files needed for the requested improvement.

Allowed Editable Files
{allowed_edit_files}

Required Changed Files
{required_edit_files}

Feature evolution rules:
- You may evolve feature construction only when `factor.py` appears in Allowed Editable Files.
- If `factor.py` is not listed, do not propose feature-engineering edits.
- Feature edits must preserve the exact input MultiIndex and must return only numeric columns.
- Time-series feature operations must be grouped by stock before rolling, diff, shift, pct_change, or expanding operations.
- Do not use future information: no negative shifts, centered windows, backward fills, label/target files, or full-sample temporal statistics.
"""


TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".md", ".txt"}

MAX_REPAIR_ROUNDS = 3
COMMON_CONTEXT_PATHS = {
    "run.py",
    "data.py",
    "evaluate.py",
}
BACKEND_CONTEXT_PATHS = {
    "ml": {"backends/ml/model.py", "backends/ml/trainer.py"},
    "dl": {
        "backends/dl/model.py",
        "backends/dl/loss.py",
        "backends/dl/trainer.py",
    },
}
FACTOR_CONTEXT_PATHS = {"factor_guard.py"}


def _format_allowed_edit_files(allowed_paths: set[str]) -> str:
    return "\n".join(f"- `{path}`" for path in sorted(allowed_paths))


def _resolve_requested_edit_paths(
    parent_code_dir: Path,
    scope: object,
    requested_paths: Optional[Iterable[str]],
    *,
    label: str,
    allow_empty: bool = False,
) -> set[str]:
    scope_paths = allowed_edit_paths(parent_code_dir, scope)
    if requested_paths is None:
        return scope_paths

    normalized: set[str] = set()
    for item in requested_paths:
        value = str(item).strip()
        rel_path = Path(value)
        if not value or rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"Invalid {label} path: {item!r}")
        normalized.add(rel_path.as_posix())

    forbidden = normalized - scope_paths
    if forbidden:
        raise ValueError(
            f"{label} contains paths outside change_scope={normalize_change_scope(scope).value}: "
            f"{sorted(forbidden)}. Scope allows: {sorted(scope_paths)}"
        )
    if not normalized and not allow_empty:
        raise ValueError(f"{label} must contain at least one editable path.")
    return normalized


def _iter_codebase_files(parent_code_dir: Path) -> List[Path]:
    files: List[Path] = []
    for path in sorted(parent_code_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"} for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        files.append(path)
    return files


def _safe_read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")


def _resolve_config_path(parent_code_dir: str) -> Path:
    resolved = Path(parent_code_dir).resolve() / "config.yaml"
    if not resolved.exists():
        raise FileNotFoundError(f"Expected config.yaml under parent_code_dir, but not found: {resolved}")
    return resolved


def _normalise_focus_files(parent_code_dir: Path, focus_files: Optional[List[str]]) -> List[Path]:
    if not focus_files:
        return []
    normalized: List[Path] = []
    for item in focus_files:
        candidate = Path(item)
        if not candidate.is_absolute():
            candidate = (parent_code_dir / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if candidate.exists() and parent_code_dir.resolve() in candidate.parents:
            normalized.append(candidate)
    return normalized


def _build_codebase_tree(parent_code_dir: Path, files: List[Path]) -> str:
    return "\n".join(str(path.relative_to(parent_code_dir)) for path in files)


def _build_codebase_payload(
    parent_code_dir: Path,
    files: List[Path],
    *,
    max_total_chars: int = 60000,
    max_file_chars: int = 24000,
) -> str:
    total_chars = 0
    sections: List[str] = []
    for path in files:
        rel_path = path.relative_to(parent_code_dir)
        content = _safe_read_text(path)
        if len(content) > max_file_chars:
            content = content[: max_file_chars - 200] + "\n\n# ... truncated for prompt brevity ...\n"
        section = f"\n### FILE: {rel_path}\n```{path.suffix.lstrip('.') or 'text'}\n{content}\n```"
        if total_chars + len(section) > max_total_chars:
            sections.append("\n### NOTE\nPrompt snapshot truncated after the most relevant files.")
            break
        sections.append(section)
        total_chars += len(section)
    return "\n".join(sections)


def _select_prompt_snapshot_files(
    parent_code_dir: Path,
    files: List[Path],
    allowed_paths: set[str],
    active_backend: str,
) -> List[Path]:
    selected_paths = set(allowed_paths) | COMMON_CONTEXT_PATHS
    involved_backends = {
        backend
        for backend in BACKEND_CONTEXT_PATHS
        if any(path.startswith(f"backends/{backend}/") for path in allowed_paths)
    }
    involved_backends.add(active_backend)
    for backend in involved_backends:
        selected_paths |= BACKEND_CONTEXT_PATHS.get(backend, set())
    if "factor.py" in allowed_paths:
        selected_paths |= FACTOR_CONTEXT_PATHS
    selected_paths.discard("config.yaml")
    return [
        path
        for path in files
        if path.relative_to(parent_code_dir).as_posix() in selected_paths
    ]


def _resolve_config_relpath(parent_code_dir: Path, config_path: Path) -> str:
    try:
        return str(config_path.relative_to(parent_code_dir))
    except ValueError:
        return str(config_path)


def _resolve_active_backend(config_path: Path) -> str:
    try:
        payload = yaml.safe_load(_safe_read_text(config_path)) or {}
    except Exception:
        return "ml"
    backend = str(payload.get("backend") or "ml").strip().lower()
    return backend if backend in BACKEND_CONTEXT_PATHS else "ml"


def _read_text_if_exists(path: Optional[Path]) -> str:
    if path is None or not path.exists() or not path.is_file():
        return ""
    return _safe_read_text(path)


def _trim_block(text: str, max_chars: int = 3000) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    if len(stripped) <= max_chars:
        return stripped
    return stripped[-max_chars:]


def _extract_failure_text_from_report(report: Dict[str, Any]) -> str:
    failed_stage = report.get("failed_stage")
    if not failed_stage:
        return "No failure recorded."

    if failed_stage == "edit_validation":
        edit_validation = report.get("edit_validation") or {}
        error_message = str(edit_validation.get("error") or "").strip()
        return error_message or "Edit validation failed."

    stage_report = report.get(failed_stage) or {}
    details: List[str] = [f"failed_stage: {failed_stage}"]

    returncode = stage_report.get("returncode")
    if returncode is not None:
        details.append(f"returncode: {returncode}")

    stderr_tail = _trim_block(str(stage_report.get("stderr_tail") or ""))
    stdout_tail = _trim_block(str(stage_report.get("stdout_tail") or ""))

    if stderr_tail:
        details.append("stderr_tail:")
        details.append(stderr_tail)
    if stdout_tail:
        details.append("stdout_tail:")
        details.append(stdout_tail)

    if len(details) == 1:
        details.append("No stdout/stderr tail captured in sandbox report.")
    return "\n".join(details)


def _build_debug_history(attempt_history: List[Dict[str, Any]]) -> str:
    if not attempt_history:
        return "None. This is the first attempt."

    def _stringify_history_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (dict, list, tuple)):
            try:
                return json.dumps(value, ensure_ascii=False, indent=2, default=str).strip()
            except Exception:
                return str(value).strip()
        return str(value).strip()

    sections: List[str] = []
    for entry in attempt_history[-2:]:
        attempt_idx = entry.get("attempt_idx")
        diff_text = _trim_block(
            _stringify_history_value(entry.get("code_diff")), max_chars=8000
        )
        error_text = _stringify_history_value(entry.get("error_text")) or "No error text recorded."

        lines = [f"Attempt {attempt_idx}"]
        lines.append("Code Diff:")
        if diff_text:
            lines.append("```diff")
            lines.append(diff_text)
            lines.append("```")
        else:
            lines.append("(no code diff)")

        lines.append("Error:")
        lines.append("```text")
        lines.append(error_text)
        lines.append("```")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _format_intervention_guidance(guidance: Any) -> Dict[str, str]:
    default = {
        "intervention_plan": "(not provided)",
        "implementation_guidance": "(not provided)",
        "evidence_context": "{}",
    }
    if guidance is None:
        return default
    if isinstance(guidance, str):
        text = guidance.strip()
        return {
            "intervention_plan": text or "(not provided)",
            "implementation_guidance": text or "(not provided)",
            "evidence_context": "{}",
        }
    if not isinstance(guidance, dict):
        text = json.dumps(guidance, ensure_ascii=False, indent=2, default=str).strip()
        return {
            "intervention_plan": text or "(not provided)",
            "implementation_guidance": text or "(not provided)",
            "evidence_context": "{}",
        }

    intervention_plan = str(
        guidance.get("primary_intervention")
        or guidance.get("intervention_summary")
        or guidance.get("solution")
        or ""
    ).strip()
    instruction = str(
        guidance.get("implementation_guidance")
        or guidance.get("instruction")
        or ""
    ).strip()
    implementation_lines: List[str] = []
    if instruction:
        implementation_lines.append(instruction)
    dataset_contract = guidance.get("dataset_contract")
    if (
        isinstance(dataset_contract, dict)
        and dataset_contract.get("mode") == "point_in_time"
    ):
        implementation_lines.append(
            "Preserve the sparse point-in-time daily universe: existing rows are the eligible "
            "securities for each date. Do not reindex to a global asset list, synthesize absent "
            "rows, fill across membership gaps, or compute cross-sectional transforms across dates."
        )
    evidence_context = {
        key: guidance[key]
        for key in (
            "observation",
            "hypothesis",
            "solution_spec",
            "change_scope",
            "recent_prior_reasoning",
            "dataset_contract",
        )
        if guidance.get(key) not in (None, "", [], {})
    }
    return {
        "intervention_plan": intervention_plan or "(not provided)",
        "implementation_guidance": "\n".join(implementation_lines).strip() or "(not provided)",
        "evidence_context": json.dumps(
            evidence_context, ensure_ascii=False, indent=2, default=str
        ),
    }


def build_model_proposal_prompt(
    parent_code_dir: str,
    guidance: Any,
    debug_history: str = "",
    focus_files: Optional[List[str]] = None,
    change_scope: object = "M",
    editable_paths: Optional[Iterable[str]] = None,
    required_edit_paths: Optional[Iterable[str]] = None,
) -> str:
    parent_dir = Path(parent_code_dir).resolve()
    cfg_path = _resolve_config_path(parent_code_dir)
    formatted_guidance = _format_intervention_guidance(guidance)
    normalized_scope = normalize_change_scope(change_scope)
    allowed_paths = _resolve_requested_edit_paths(
        parent_dir,
        normalized_scope,
        editable_paths,
        label="editable_paths",
    )
    required_paths = (
        _resolve_requested_edit_paths(
            parent_dir,
            normalized_scope,
            required_edit_paths,
            label="required_edit_paths",
            allow_empty=True,
        )
        if required_edit_paths is not None
        else set()
    )
    if not required_paths.issubset(allowed_paths):
        raise ValueError(
            "required_edit_paths must be a subset of editable_paths; "
            f"missing from editable_paths: {sorted(required_paths - allowed_paths)}"
        )

    all_files = _iter_codebase_files(parent_dir)
    files = _select_prompt_snapshot_files(
        parent_dir,
        all_files,
        allowed_paths,
        active_backend=_resolve_active_backend(cfg_path),
    )
    prioritized = _normalise_focus_files(parent_dir, focus_files)
    prioritized = [path for path in prioritized if path in files]
    prioritized_set = {path.resolve() for path in prioritized}
    ordered_files = prioritized + [path for path in files if path.resolve() not in prioritized_set]

    return USER_TEMPLATE.format(
        intervention_plan=formatted_guidance["intervention_plan"],
        implementation_guidance=formatted_guidance["implementation_guidance"],
        evidence_context=formatted_guidance["evidence_context"],
        config_relpath=_resolve_config_relpath(parent_dir, cfg_path),
        config_content=_safe_read_text(cfg_path),
        codebase_tree=_build_codebase_tree(parent_dir, all_files),
        codebase_files=_build_codebase_payload(parent_dir, ordered_files),
        debug_history=debug_history.strip(),
        allowed_edit_files=_format_allowed_edit_files(allowed_paths),
        required_edit_files=(
            _format_allowed_edit_files(required_paths)
            if required_paths
            else "- None beyond producing at least one allowed edit."
        ),
    )


def _validate_llm_edit_response(response: Any, allowed_edit_paths: set[str]) -> Dict[str, Any]:
    if not isinstance(response, dict):
        raise ValueError("LLM response must be a JSON object.")
    edits = response.get("edits")
    if not isinstance(edits, list):
        raise ValueError("LLM response must contain an `edits` list.")
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(f"Edit #{idx} must be an object.")
        action = edit.get("action")
        rel_path = edit.get("path")
        if action not in {"update", "create", "delete"}:
            raise ValueError(f"Edit #{idx} has invalid action: {action}")
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError(f"Edit #{idx} must contain a non-empty path.")
        rel_path_obj = Path(rel_path)
        if rel_path_obj.is_absolute() or ".." in rel_path_obj.parts:
            raise ValueError(f"Edit #{idx} path escapes parent_code_dir: {rel_path}")
        normalized_rel_path = rel_path_obj.as_posix()
        if normalized_rel_path not in allowed_edit_paths:
            raise ValueError(
                f"Edit #{idx} targets forbidden path '{normalized_rel_path}'. "
                f"Allowed editable files: {sorted(allowed_edit_paths)}"
            )
        if action in {"update", "create"} and not isinstance(edit.get("content"), str):
            raise ValueError(f"Edit #{idx} with action={action} must include string content.")
    return response


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def _apply_edit_plan(
    target_dir: Path,
    edit_response: Dict[str, Any],
    allowed_edit_paths: set[str],
) -> List[str]:
    target_root = target_dir.resolve()
    changed_paths: List[str] = []
    for edit in edit_response.get("edits", []):
        rel_path = Path(edit["path"])
        normalized_rel_path = rel_path.as_posix()
        if normalized_rel_path not in allowed_edit_paths:
            raise ValueError(
                f"Refusing to edit forbidden path: {normalized_rel_path}. "
                f"Allowed editable files: {sorted(allowed_edit_paths)}"
            )
        abs_path = (target_dir / rel_path).resolve()
        if target_root not in abs_path.parents and abs_path != target_root:
            raise ValueError(f"Refusing to edit path outside target dir: {rel_path}")
        action = edit["action"]
        if action == "delete":
            if abs_path.exists():
                abs_path.unlink()
                changed_paths.append(str(rel_path))
            continue
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(edit["content"], encoding="utf-8")
        changed_paths.append(str(rel_path))
    return changed_paths


def _compute_git_diff(original_dir: Path, modified_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--no-index", "--", str(original_dir), str(modified_dir)],
        capture_output=True,
        text=True,
    )
    if proc.returncode not in {0, 1}:
        raise RuntimeError(f"Failed to compute git diff.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def _changed_paths_against_original(
    original_dir: Path,
    modified_dir: Path,
    candidate_paths: Iterable[str],
) -> set[str]:
    changed: set[str] = set()
    for rel_path in candidate_paths:
        original = original_dir / rel_path
        modified = modified_dir / rel_path
        if original.exists() != modified.exists():
            changed.add(rel_path)
            continue
        if original.is_file() and modified.is_file():
            if original.read_bytes() != modified.read_bytes():
                changed.add(rel_path)
    return changed


def _build_repair_context(
    base_context: Optional[Dict[str, Any]],
    attempt_idx: int,
) -> Dict[str, Any]:
    repair_context = dict(base_context or {})
    repair_context["repair_attempt"] = attempt_idx
    return repair_context


def _record_attempt_history(
    attempt_history: List[Dict[str, Any]],
    *,
    attempt_idx: int,
    error_text: Any,
    code_diff: str = "",
) -> None:
    attempt_history.append(
        {
            "attempt_idx": attempt_idx,
            "code_diff": code_diff,
            "error_text": error_text,
        }
    )


def propose_model_codebase(
    parent_code_dir: str,
    run_dir: str,
    llm: OpenAILLM,
    protocol_config: Optional[Dict[str, Any]] = None,
    proposal_context: Optional[Dict[str, Any]] = None,
    focus_files: Optional[List[str]] = None,
    run_full_after_debug: bool = True,
    smoke_num_dates: int = 20,
    max_repair_rounds: int = MAX_REPAIR_ROUNDS,
    change_scope: object = "M",
    editable_paths: Optional[Iterable[str]] = None,
    required_edit_paths: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    run_dir_path = Path(run_dir).resolve()
    run_dir_path.mkdir(parents=True, exist_ok=True)
    codebase_name = Path(parent_code_dir).resolve().name
    original_code_dir = run_dir_path / "original_code" / codebase_name
    working_code_dir = run_dir_path / "working_code" / codebase_name
    shutil.rmtree(original_code_dir.parent, ignore_errors=True)
    shutil.rmtree(working_code_dir.parent, ignore_errors=True)
    original_code_dir.parent.mkdir(parents=True, exist_ok=True)
    working_code_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(parent_code_dir, original_code_dir, dirs_exist_ok=True)
    shutil.copytree(parent_code_dir, working_code_dir, dirs_exist_ok=True)
    normalized_scope = normalize_change_scope(change_scope)
    allowed_paths = _resolve_requested_edit_paths(
        original_code_dir,
        normalized_scope,
        editable_paths,
        label="editable_paths",
    )
    required_paths = (
        _resolve_requested_edit_paths(
            original_code_dir,
            normalized_scope,
            required_edit_paths,
            label="required_edit_paths",
            allow_empty=True,
        )
        if required_edit_paths is not None
        else set()
    )
    if not required_paths.issubset(allowed_paths):
        raise ValueError(
            "required_edit_paths must be a subset of editable_paths; "
            f"missing from editable_paths: {sorted(required_paths - allowed_paths)}"
        )

    validated_response: Optional[Dict[str, Any]] = None
    attempt_history: List[Dict[str, Any]] = []

    for attempt_idx in range(max_repair_rounds + 1):
        attempt_dir = run_dir_path / "attempts" / f"attempt_{attempt_idx:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        prompt = build_model_proposal_prompt(
            parent_code_dir=str(working_code_dir),
            guidance=proposal_context,
            debug_history=_build_debug_history(attempt_history),
            focus_files=focus_files,
            change_scope=normalized_scope,
            editable_paths=allowed_paths,
            required_edit_paths=required_paths,
        )
        (attempt_dir / "llm_prompt.txt").write_text(prompt, encoding="utf-8")

        response = get_llm_response(
            user_message=prompt,
            system_message=SYSTEM_MESSAGE,
            llm=llm,
        )
        if response is None:
            raise RuntimeError("Model propose LLM returned no valid JSON response.")

        try:
            validated_response = _validate_llm_edit_response(response, allowed_paths)
        except Exception as e:
            error_text = str(e).strip() or "Edit validation failed."
            _dump_json(attempt_dir / "llm_response.invalid.json", response)
            _record_attempt_history(
                attempt_history,
                attempt_idx=attempt_idx,
                error_text=error_text,
            )
            continue

        _dump_json(attempt_dir / "llm_response.json", validated_response)

        if not validated_response.get("edits"):
            _record_attempt_history(
                attempt_history,
                attempt_idx=attempt_idx,
                error_text="LLM returned zero code edits.",
            )
            continue

        attempt_input_code_dir = attempt_dir / "attempt_input_code" / codebase_name
        shutil.rmtree(attempt_input_code_dir.parent, ignore_errors=True)
        attempt_input_code_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(working_code_dir, attempt_input_code_dir, dirs_exist_ok=True)

        _apply_edit_plan(working_code_dir, validated_response, allowed_paths)

        actual_changed_paths = _changed_paths_against_original(
            original_code_dir,
            working_code_dir,
            allowed_paths,
        )
        missing_required_paths = required_paths - actual_changed_paths
        if missing_required_paths:
            _record_attempt_history(
                attempt_history,
                attempt_idx=attempt_idx,
                code_diff=_compute_git_diff(attempt_input_code_dir, working_code_dir),
                error_text=(
                    "Candidate is incomplete: these required files do not have an actual "
                    f"diff from the parent codebase: {sorted(missing_required_paths)}"
                ),
            )
            continue

        sandbox_report = execute_proposed_experiment_in_sandbox(
            proposal=validated_response,
            parent_code_dir=str(attempt_input_code_dir),
            run_dir=str(attempt_dir),
            smoke_num_dates=smoke_num_dates,
            run_full=run_full_after_debug,
            protocol_config=protocol_config,
            change_scope=normalized_scope,
        )
        if sandbox_report.get("overall_status") == "passed":
            break
        _record_attempt_history(
            attempt_history,
            attempt_idx=attempt_idx,
            code_diff=_compute_git_diff(attempt_input_code_dir, working_code_dir),
            error_text=_extract_failure_text_from_report(sandbox_report),
        )
    else:
        raise RuntimeError("Model propose repair loop exhausted all retries without passing validation.")

    final_diff = _compute_git_diff(original_code_dir, working_code_dir)
    (run_dir_path / "code.diff").write_text(final_diff, encoding="utf-8")
    final_changed_paths = _changed_paths_against_original(
        original_code_dir,
        working_code_dir,
        allowed_paths,
    )
    result = {
        "summary": validated_response.get("summary") if validated_response else None,
        "rationale": validated_response.get("rationale", []) if validated_response else [],
        "checks_focus": validated_response.get("checks_focus", []) if validated_response else [],
        "changed_paths": sorted(final_changed_paths),
        "allowed_edit_paths": sorted(allowed_paths),
        "required_edit_paths": sorted(required_paths),
        "change_scope": normalized_scope.value,
        "original_code_dir": str(original_code_dir),
        "working_code_dir": str(working_code_dir),
    }
    _dump_json(run_dir_path / "model_propose_result.json", result)
    _dump_json(run_dir_path / "Debug_History.json", attempt_history)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-driven model code proposal with sandbox validation.")
    parser.add_argument("--parent-code-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--focus-file", action="append", default=[])
    parser.add_argument("--smoke-num-dates", type=int, default=20)
    parser.add_argument("--max-repair-rounds", type=int, default=MAX_REPAIR_ROUNDS)
    parser.add_argument("--skip-full-run", action="store_true")
    parser.add_argument("--model", type=str, default="gpt-4.1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry_delay", type=int, default=5)
    parser.add_argument("--proposal-context-json", type=str, default=None)
    args = parser.parse_args()

    proposal_context = None
    if args.proposal_context_json:
        proposal_context = json.loads(args.proposal_context_json)

    llm = get_llm(args)
    result = propose_model_codebase(
        parent_code_dir=args.parent_code_dir,
        run_dir=args.run_dir,
        llm=llm,
        proposal_context=proposal_context,
        focus_files=args.focus_file,
        run_full_after_debug=not args.skip_full_run,
        smoke_num_dates=args.smoke_num_dates,
        max_repair_rounds=args.max_repair_rounds,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
