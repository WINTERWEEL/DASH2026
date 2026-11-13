from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from dash.execution.edit_scope import allowed_edit_paths, normalize_change_scope


_CONFIG_YAML = Path(__file__).resolve().parents[2] / "config.yaml"

def _load_docker_config() -> Dict[str, Any]:

    try:
        with open(_CONFIG_YAML, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return raw.get("Docker") or {}
    except Exception:
        return {}

_DOCKER_CFG = _load_docker_config()
DOCKER_IMAGE = os.getenv("QAGENT_DOCKER_IMAGE", _DOCKER_CFG.get("image", "ml_sandbox"))


def configure_docker(docker_cfg: Optional[Dict[str, Any]]) -> None:

    global _DOCKER_CFG, DOCKER_IMAGE
    _DOCKER_CFG = copy.deepcopy(docker_cfg or {})
    DOCKER_IMAGE = os.getenv(
        "QAGENT_DOCKER_IMAGE",
        _DOCKER_CFG.get("image", "ml_sandbox"),
    )


def _resolve_experiment_config_path(parent_code_dir: str | Path) -> Path:
    resolved = Path(parent_code_dir).resolve() / "config.yaml"
    if not resolved.exists():
        raise FileNotFoundError(f"Expected config.yaml under parent_code_dir, but not found: {resolved}")
    return resolved


def _normalise_protocol_config(protocol_cfg: Dict[str, Any]) -> Dict[str, Any]:
    protocol = copy.deepcopy(protocol_cfg or {})
    dataset_cfg = protocol.get("dataset")
    if isinstance(dataset_cfg, dict) and "dataset" in dataset_cfg and len(dataset_cfg) == 1:
        nested = dataset_cfg.get("dataset")
        if isinstance(nested, dict):
            protocol["dataset"] = nested
            dataset_cfg = nested
    if isinstance(dataset_cfg, dict) and "inference_range" in dataset_cfg and "evaluate_range" not in dataset_cfg:
        dataset_cfg["evaluate_range"] = dataset_cfg.pop("inference_range")
    return protocol


def _flatten_protocol_splits(dataset_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    splits_cfg = dataset_cfg.get("splits")
    if isinstance(splits_cfg, list):
        return copy.deepcopy(splits_cfg)
    if not isinstance(splits_cfg, dict):
        return []

    flat_splits: List[Dict[str, Any]] = []
    search_cfg = splits_cfg.get("search")
    if isinstance(search_cfg, dict):
        flat_splits.extend(copy.deepcopy(search_cfg.get("variable") or []))
        flat_splits.extend(copy.deepcopy(search_cfg.get("common") or []))
    elif isinstance(search_cfg, list):
        flat_splits.extend(copy.deepcopy(search_cfg))

    evaluate_cfg = splits_cfg.get("evaluate") or []
    if isinstance(evaluate_cfg, list):
        flat_splits.extend(copy.deepcopy(evaluate_cfg))
    return flat_splits


def _build_runtime_experiment_config(
    editable_cfg: Dict[str, Any],
    protocol_cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    runtime_cfg = copy.deepcopy(editable_cfg or {})
    normalized_protocol_cfg = _normalise_protocol_config(protocol_cfg or {})
    dataset_cfg = copy.deepcopy(normalized_protocol_cfg.get("dataset") or {})
    if dataset_cfg:
        runtime_splits = _flatten_protocol_splits(dataset_cfg)
        if runtime_splits:
            dataset_cfg["splits"] = runtime_splits
        runtime_cfg["dataset"] = dataset_cfg
    for key, value in normalized_protocol_cfg.items():
        if key == "dataset" or key in runtime_cfg:
            continue
        runtime_cfg[key] = copy.deepcopy(value)
    return runtime_cfg


def _load_runtime_experiment_config(
    parent_code_dir: str | Path,
    protocol_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if protocol_config is None:
        raise ValueError("protocol_config must be provided explicitly.")
    editable_path = _resolve_experiment_config_path(parent_code_dir)
    with open(editable_path, "r", encoding="utf-8") as f:
        editable_cfg = yaml.safe_load(f) or {}
    return _build_runtime_experiment_config(editable_cfg, protocol_config)


def _ensure_docker_image_available(image_name: str) -> None:
    inspect_cmd = ["docker", "image", "inspect", image_name]
    proc = subprocess.run(inspect_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Docker image is not available.\n"
            f"Missing image: {image_name}\n"
            "Please either:\n"
            f"1) Build/tag the image locally as '{image_name}', or\n"
            "2) Set environment variable QAGENT_DOCKER_IMAGE to an existing local image name.\n"
            f"Original docker inspect stderr:\n{proc.stderr}"
        )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _resolve_candidate_config_path(parent_code_dir: Path, candidate_code_dir: Path, config_path: Path) -> Path:
    try:
        rel_path = config_path.resolve().relative_to(parent_code_dir.resolve())
        return candidate_code_dir / rel_path
    except ValueError:
        return candidate_code_dir / config_path.name


def _copy_codebase(src_dir: Path, dst_dir: Path) -> None:
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)


def _apply_proposal_to_codebase(
    code_dir: Path,
    proposal: Dict[str, Any],
    change_scope: object,
) -> List[Dict[str, Any]]:
    code_root = code_dir.resolve()
    allowed_paths = allowed_edit_paths(code_root, change_scope)
    applied: List[Dict[str, Any]] = []
    for raw_edit in proposal.get("edits", []) or []:
        if not isinstance(raw_edit, dict):
            raise TypeError("Each proposal edit must be a dict.")
        rel_path = raw_edit.get("path")
        action = str(raw_edit.get("action", "rewrite")).lower()
        if not rel_path or not isinstance(rel_path, str):
            raise ValueError("Each proposal edit must include a relative string path.")
        normalized_rel_path = Path(rel_path).as_posix()
        if normalized_rel_path not in allowed_paths:
            raise ValueError(
                f"Forbidden edit path '{normalized_rel_path}'. "
                f"Allowed editable files: {sorted(allowed_paths)}"
            )
        target = (code_dir / rel_path).resolve()
        if target != code_root and code_root not in target.parents:
            raise ValueError(f"Edit path escapes codebase root: {rel_path}")

        if action in {"rewrite", "update", "create"}:
            content = raw_edit.get("content")
            if not isinstance(content, str):
                raise ValueError(f"Edit {rel_path} with action {action} must include string content.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        elif action == "delete":
            if target.exists():
                target.unlink()
        else:
            raise ValueError(f"Unsupported edit action '{action}' for {rel_path}.")

        applied.append({"path": rel_path, "action": action, "reason": raw_edit.get("reason")})
    return applied


def _build_git_diff(original_dir: Path, candidate_dir: Path) -> str:
    cmd = [
        "git",
        "--no-pager",
        "diff",
        "--no-index",
        "--",
        str(original_dir),
        str(candidate_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"git diff --no-index failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def _docker_python_snippet(run_dir: Path, snippet: str, extra_mounts: Optional[List[str]] = None) -> List[str]:
    cidfile = run_dir / ".docker.cid"
    cidfile.unlink(missing_ok=True)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--cidfile",
        str(cidfile),
        "--network",
        "none",
        "-v",
        f"{run_dir}:/workspace/run",
    ]

    gpus = _DOCKER_CFG.get("gpus", 0)
    if gpus == -1:
        cmd.extend(["--gpus", "all"])
    elif isinstance(gpus, int) and gpus > 0:
        cmd.extend(["--gpus", str(gpus)])

    cpus = _DOCKER_CFG.get("cpus")
    if cpus is not None:
        cmd.extend(["--cpus", str(cpus)])

    memory = _DOCKER_CFG.get("memory")
    if memory is not None:
        cmd.extend(["--memory", str(memory)])

    shm_size = _DOCKER_CFG.get("shm_size")
    if shm_size is not None:
        cmd.extend(["--shm-size", str(shm_size)])

    for vol in _DOCKER_CFG.get("volumes", []):
        cmd.extend(["-v", vol])
    for mount_spec in extra_mounts or []:
        cmd.extend(["-v", mount_spec])


    writable_artifact_snippet = f"import os; os.umask(0); {snippet}"
    cmd.extend([DOCKER_IMAGE, "python", "-c", writable_artifact_snippet])
    return cmd


def _docker_cidfile(cmd: List[str]) -> Optional[Path]:
    try:
        return Path(cmd[cmd.index("--cidfile") + 1])
    except (ValueError, IndexError):
        return None


def _terminate_timed_out_container(cmd: List[str]) -> str:
    cidfile = _docker_cidfile(cmd)
    if cidfile is None or not cidfile.exists():
        return "Docker cidfile was unavailable; no container cleanup was attempted."
    try:
        container_id = cidfile.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return f"Cannot read Docker cidfile: {exc}; candidate execution remains failed."
    if not container_id:
        return "Docker cidfile was empty; no container cleanup was attempted."
    try:
        cleanup = subprocess.run(
            ["docker", "kill", container_id],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            f"Docker container {container_id} cleanup timed out after 30 seconds; "
            "candidate execution remains failed."
        )
    except OSError as exc:
        return f"Docker container {container_id} cleanup failed: {exc}"
    detail = (cleanup.stdout or cleanup.stderr or "").strip()
    return f"Docker container {container_id} cleanup exit={cleanup.returncode}: {detail}"


def _run_subprocess(
    cmd: List[str],
    log_prefix: Path,
    check: bool = True,
    timeout_seconds: Optional[float] = None,
) -> subprocess.CompletedProcess:
    timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None and float(timeout_seconds) > 0
        else None
    )
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        cleanup_detail = _terminate_timed_out_container(cmd)

        def as_text(value: object) -> str:
            if value is None:
                return ""
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
            return str(value)

        stderr = as_text(exc.stderr)
        timeout_detail = f"QAgent execution timeout after {timeout:g} seconds."
        stderr = "\n".join(part for part in (stderr, timeout_detail, cleanup_detail) if part)
        proc = subprocess.CompletedProcess(
            cmd,
            124,
            stdout=as_text(exc.stdout),
            stderr=stderr,
        )
        proc.timed_out = True
        proc.timeout_seconds = timeout
    finally:
        cidfile = _docker_cidfile(cmd)
        if cidfile is not None:
            cidfile.unlink(missing_ok=True)
    _write_text(log_prefix.with_suffix(".stdout.log"), proc.stdout or "")
    _write_text(log_prefix.with_suffix(".stderr.log"), proc.stderr or "")
    if check and proc.returncode != 0:
        raise RuntimeError(
            "Command failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Exit code: {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return proc


def _parse_prefixed_json(stdout: str, prefix: str) -> Optional[Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def _build_stage_report(stage_name: str, proc: subprocess.CompletedProcess, log_prefix: Path) -> Dict[str, Any]:
    report = {
        "stage": stage_name,
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "stdout_log": str(log_prefix.with_suffix(".stdout.log")),
        "stderr_log": str(log_prefix.with_suffix(".stderr.log")),
        "stdout_tail": (proc.stdout or "")[-4000:],
        "stderr_tail": (proc.stderr or "")[-4000:],
    }
    if getattr(proc, "timed_out", False):
        report.update(
            timed_out=True,
            failure_reason="docker_timeout",
            timeout_seconds=proc.timeout_seconds,
        )
    return report


def _build_dataset_mounts(runtime_cfg: Dict[str, Any]) -> List[str]:
    dataset_cfg = runtime_cfg.get("dataset", {})
    mounts: List[str] = []
    for key in ("x_path", "y_path", "w_path"):
        src = Path(dataset_cfg[key]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Configured dataset path does not exist: {src}")
        mounts.append(f"{src}:{src}:ro")
    return mounts


def _build_dataset_mounts_for_external_inputs(runtime_cfg: Dict[str, Any], include_keys: tuple[str, ...]) -> List[str]:
    dataset_cfg = runtime_cfg.get("dataset", {})
    mounts: List[str] = []
    for key in include_keys:
        src = Path(dataset_cfg[key]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Configured dataset path does not exist: {src}")
        mounts.append(f"{src}:{src}:ro")
    return mounts


def _build_container_dataset_mapping(
    runtime_cfg: Dict[str, Any],
    include_keys: tuple[str, ...],
) -> tuple[List[str], Dict[str, str]]:
    dataset_cfg = runtime_cfg.get("dataset", {})
    mounts: List[str] = []
    container_paths: Dict[str, str] = {}
    container_root = Path("/workspace/run/datasets")
    keys = list(include_keys)
    for key in ("label_available_on_path", "label_calendar_path"):
        if dataset_cfg.get(key) and key not in keys:
            keys.append(key)
    for key in keys:
        src = Path(dataset_cfg[key]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Configured dataset path does not exist: {src}")
        suffix = src.suffix or ".bin"
        container_path = str(container_root / f"{key}{suffix}")
        mounts.append(f"{src}:{container_path}:ro")
        container_paths[key] = container_path
    return mounts, container_paths


def _rewrite_dataset_paths_for_container(runtime_cfg: Dict[str, Any], container_paths: Dict[str, str]) -> Dict[str, Any]:
    rewritten_cfg = copy.deepcopy(runtime_cfg)
    rewritten_cfg.setdefault("dataset", {})
    for key, container_path in container_paths.items():
        rewritten_cfg["dataset"][key] = container_path
    return rewritten_cfg


def _extract_available_dates_from_full_data(
    run_dir_path: Path,
    runtime_cfg: Dict[str, Any],
    dataset_mounts: List[str],
    docker_timeout_seconds: Optional[float] = None,
) -> List[int]:
    cfg_json_path = run_dir_path / "runtime_cfg_for_smoke.json"
    result_json_path = run_dir_path / "smoke_dates.json"
    _write_json(cfg_json_path, runtime_cfg)
    snippet = """
import json
import pathlib
import pandas as pd

cfg = json.load(open('/workspace/run/runtime_cfg_for_smoke.json', 'r'))
x_path = pathlib.Path(cfg['dataset']['x_path'])
x_df = pd.read_parquet(x_path)
if isinstance(x_df.index, pd.MultiIndex) and 'date' in x_df.index.names:
    dates = x_df.index.get_level_values('date')
else:
    dates = x_df.index
date_series = pd.Series(dates)
if pd.api.types.is_datetime64_any_dtype(date_series):
    normalized_dates = pd.to_datetime(date_series).dt.strftime('%Y%m%d').astype(int).tolist()
else:
    normalized_dates = date_series.astype(int).tolist()
json.dump({'available_dates': sorted(set(normalized_dates))}, open('/workspace/run/smoke_dates.json', 'w'))
"""
    log_prefix = run_dir_path / "logs" / "smoke_date_scan"
    _run_subprocess(
        _docker_python_snippet(
            run_dir_path,
            snippet,
            extra_mounts=dataset_mounts,
        ),
        log_prefix,
        check=True,
        timeout_seconds=docker_timeout_seconds,
    )
    if not result_json_path.exists():
        raise RuntimeError("Smoke date scan did not produce metadata json.")
    with open(result_json_path, "r", encoding="utf-8") as f:
        result = json.load(f)
    return [int(v) for v in result["available_dates"]]


def _build_smoke_splits(runtime_cfg: Dict[str, Any], available_dates: List[int], smoke_num_dates: int) -> List[Dict[str, List[int]]]:
    splits = runtime_cfg.get("dataset", {}).get("splits", [])
    if not splits:
        raise ValueError("Config must contain dataset.splits for smoke run generation.")
    base_split = splits[0]
    lookback = int(runtime_cfg.get("dataset", {}).get("lookback_window", 10))
    dilation = int(runtime_cfg.get("dataset", {}).get("dilation", 1))
    from experiments.base.label_boundary import label_horizon

    horizon = label_horizon(runtime_cfg["dataset"])
    min_required_dates = lookback * dilation + horizon + 2
    target_n_dates = max(int(smoke_num_dates), min_required_dates)
    valid_dates = [
        date_value
        for date_value in available_dates
        if int(base_split["valid_range"][0]) <= date_value <= int(base_split["valid_range"][1])
    ]
    n_dates = min(target_n_dates, len(valid_dates))
    if n_dates <= 0:
        raise ValueError("Unable to build smoke splits because no dates overlap the requested valid range.")
    train_dates = [date for date in available_dates
                   if int(base_split["train_range"][0]) <= date <= int(base_split["train_range"][1])]
    train_dates = train_dates[-target_n_dates:]
    if len(train_dates) <= horizon or n_dates <= horizon:
        raise ValueError("Smoke train and valid ranges must contain labels mature before their own ends")
    return [{"train_range": [int(train_dates[0]), int(train_dates[-1])],
             "valid_range": [int(valid_dates[0]), int(valid_dates[n_dates - 1])]}]


def _cleanup_smoke_artifacts(run_dir_path: Path) -> None:
    removable_paths = [
        run_dir_path / "runtime_cfg_for_smoke.json",
        run_dir_path / "smoke_dates.json",
        run_dir_path / "config.smoke.yaml",
        run_dir_path / "outputs" / "smoke",
    ]
    for path in removable_paths:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()


def _prepare_experiment_sandbox(
    proposal: Dict[str, Any],
    parent_code_dir: str,
    run_dir: str,
    smoke_num_dates: int,
    run_smoke: bool = True,
    protocol_config: Optional[Dict[str, Any]] = None,
    change_scope: object = "M",
    docker_timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    run_dir_path = Path(run_dir).resolve()
    run_dir_path.mkdir(parents=True, exist_ok=True)

    sandbox_dir = run_dir_path / "sandbox"
    original_root = sandbox_dir / "original"
    candidate_root = sandbox_dir / "candidate"
    outputs_dir = run_dir_path / "outputs"
    codebase_name = Path(parent_code_dir).name
    original_code_dir = original_root / codebase_name
    candidate_code_dir = candidate_root / codebase_name

    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    for path in [original_root, candidate_root, outputs_dir]:
        path.mkdir(parents=True, exist_ok=True)

    config_path_obj = _resolve_experiment_config_path(parent_code_dir)
    original_cfg = _load_runtime_experiment_config(parent_code_dir, protocol_config=protocol_config)

    dataset_cfg = original_cfg.get("dataset", {})
    dataset_keys = ["x_path", "y_path", "w_path"]
    if dataset_cfg.get("index_path"):
        dataset_keys.append("index_path")
    dataset_paths: Dict[str, str] = {}
    for key in dataset_keys:
        src = Path(dataset_cfg[key]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Configured dataset path does not exist: {src}")
        dataset_paths[key] = str(src)

    parent_code_dir_path = Path(parent_code_dir).resolve()
    _copy_codebase(parent_code_dir_path, original_code_dir)
    _copy_codebase(parent_code_dir_path, candidate_code_dir)
    normalized_scope = normalize_change_scope(change_scope)
    applied_edits = _apply_proposal_to_codebase(
        candidate_code_dir, proposal, normalized_scope
    )
    allowed_paths = allowed_edit_paths(original_code_dir, normalized_scope)

    candidate_config_path = _resolve_candidate_config_path(
        parent_code_dir=parent_code_dir_path,
        candidate_code_dir=candidate_code_dir,
        config_path=config_path_obj,
    )
    runtime_cfg = original_cfg
    if candidate_config_path.exists():
        with open(candidate_config_path, "r", encoding="utf-8") as f:
            candidate_editable_cfg = yaml.safe_load(f) or {}
        runtime_cfg = copy.deepcopy(original_cfg)
        runtime_cfg.update(candidate_editable_cfg)
        runtime_cfg["dataset"] = copy.deepcopy(original_cfg.get("dataset") or {})

    dataset_mounts, container_dataset_paths = _build_container_dataset_mapping(
        runtime_cfg,
        include_keys=tuple(dataset_keys),
    )
    runtime_cfg_in_container = _rewrite_dataset_paths_for_container(runtime_cfg, container_dataset_paths)

    smoke_splits: List[Dict[str, List[int]]] = []
    if run_smoke:
        available_dates = _extract_available_dates_from_full_data(
            run_dir_path,
            runtime_cfg_in_container,
            dataset_mounts,
            docker_timeout_seconds=docker_timeout_seconds,
        )
        smoke_splits = _build_smoke_splits(
            runtime_cfg, available_dates, smoke_num_dates
        )

    diff_text = _build_git_diff(original_code_dir, candidate_code_dir)
    _write_text(run_dir_path / "code.diff", diff_text)
    _write_json(run_dir_path / "applied_edits.json", applied_edits)

    sandbox_cfg = _rewrite_dataset_paths_for_container(runtime_cfg, container_dataset_paths)
    sandbox_cfg.setdefault("trainer", {})
    sandbox_cfg["trainer"]["outdir"] = "/workspace/run/outputs/full"

    smoke_cfg = copy.deepcopy(sandbox_cfg)
    smoke_cfg["dataset"]["splits"] = smoke_splits
    smoke_cfg["trainer"]["outdir"] = "/workspace/run/outputs/smoke"

    sandbox_config_path = run_dir_path / "config.sandbox.yaml"
    smoke_config_path = run_dir_path / "config.smoke.yaml"
    _write_text(run_dir_path / "proposal_summary.txt", str(proposal.get("summary", "")).strip())
    with open(sandbox_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(sandbox_cfg, f, sort_keys=False)
    with open(smoke_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(smoke_cfg, f, sort_keys=False)

    metadata = {
        "run_dir": str(run_dir_path),
        "sandbox_dir": str(sandbox_dir),
        "original_code_dir": str(original_code_dir),
        "candidate_code_dir": str(candidate_code_dir),
        "candidate_config_path": str(candidate_config_path),
        "sandbox_config_path": str(sandbox_config_path),
        "dataset_paths": dataset_paths,
        "container_dataset_paths": container_dataset_paths,
        "smoke_splits": smoke_splits,
        "allowed_edit_paths": sorted(allowed_paths),
        "change_scope": normalized_scope.value,
        "applied_edits": applied_edits,
    }
    _write_json(run_dir_path / "sandbox_metadata.json", metadata)
    return {
        "run_dir": run_dir_path,
        "sandbox_dir": sandbox_dir,
        "original_code_dir": original_code_dir,
        "candidate_code_dir": candidate_code_dir,
        "candidate_config_path": candidate_config_path,
        "sandbox_config_path": sandbox_config_path,
        "smoke_config_path": smoke_config_path,
        "dataset_paths": dataset_paths,
        "dataset_mounts": dataset_mounts,
        "smoke_splits": smoke_splits,
        "applied_edits": applied_edits,
    }


def execute_proposed_experiment_in_sandbox(
    proposal: Dict[str, Any],
    parent_code_dir: str,
    run_dir: str,
    smoke_num_dates: int = 20,
    run_full: bool = True,
    run_smoke: bool = True,
    protocol_config: Optional[Dict[str, Any]] = None,
    change_scope: object = "M",
    full_run_timeout_seconds: Optional[float] = None,
    docker_timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    _ensure_docker_image_available(DOCKER_IMAGE)
    prepared = _prepare_experiment_sandbox(
        proposal=proposal,
        parent_code_dir=parent_code_dir,
        run_dir=run_dir,
        smoke_num_dates=smoke_num_dates,
        run_smoke=run_smoke,
        protocol_config=protocol_config,
        change_scope=change_scope,
        docker_timeout_seconds=docker_timeout_seconds,
    )
    run_dir_path = prepared["run_dir"]

    result_prefix = "RESULT_JSON::"
    candidate_parent_in_container = "/workspace/run/sandbox/candidate"
    codebase_module = f"{Path(parent_code_dir).resolve().name}.run"
    static_snippet = (
        "import compileall,importlib,sys; "
        f"sys.path.insert(0, '{candidate_parent_in_container}'); "
        f"ok = compileall.compile_dir('{candidate_parent_in_container}', quiet=1, maxlevels=10); "
        f"importlib.import_module({json.dumps(codebase_module)}); "
        "print('STATIC_CHECK::' + ('ok' if ok else 'failed')); "
        "raise SystemExit(0 if ok else 1)"
    )
    smoke_snippet = (
        "import importlib,json,sys,yaml; "
        f"sys.path.insert(0, '{candidate_parent_in_container}'); "
        f"run = importlib.import_module({json.dumps(codebase_module)}).run; "
        "cfg = yaml.safe_load(open('/workspace/run/config.smoke.yaml', 'r')); "
        "res = run(cfg); "
        f"print('{result_prefix}' + json.dumps(res, default=str))"
    )
    full_snippet = (
        "import importlib,json,sys,yaml; "
        f"sys.path.insert(0, '{candidate_parent_in_container}'); "
        f"run = importlib.import_module({json.dumps(codebase_module)}).run; "
        "cfg = yaml.safe_load(open('/workspace/run/config.sandbox.yaml', 'r')); "
        "res = run(cfg); "
        f"print('{result_prefix}' + json.dumps(res, default=str))"
    )

    static_log_prefix = run_dir_path / "logs" / "static_check"
    static_proc = _run_subprocess(
        _docker_python_snippet(run_dir_path, static_snippet, extra_mounts=prepared["dataset_mounts"]),
        static_log_prefix,
        check=False,
        timeout_seconds=docker_timeout_seconds,
    )
    static_report = _build_stage_report("static_check", static_proc, static_log_prefix)
    if not static_report["passed"]:
        execution_report = {
            "proposal_summary": proposal.get("summary"),
            "applied_edits": prepared["applied_edits"],
            "code_diff_path": str(run_dir_path / "code.diff"),
            "overall_status": "failed",
            "failed_stage": "static_check",
            "static_check": static_report,
        }
        _write_json(run_dir_path / "execution_report.json", execution_report)
        _cleanup_smoke_artifacts(run_dir_path)
        return execution_report

    if run_smoke:
        smoke_log_prefix = run_dir_path / "logs" / "smoke_run"
        smoke_proc = _run_subprocess(
            _docker_python_snippet(
                run_dir_path,
                smoke_snippet,
                extra_mounts=prepared["dataset_mounts"],
            ),
            smoke_log_prefix,
            check=False,
            timeout_seconds=docker_timeout_seconds,
        )
        smoke_stage_report = _build_stage_report(
            "smoke_run", smoke_proc, smoke_log_prefix
        )
        smoke_result = (
            _parse_prefixed_json(smoke_proc.stdout, result_prefix)
            if smoke_stage_report["passed"] else None
        )
        if not smoke_stage_report["passed"] or smoke_result is None:
            execution_report = {
                "proposal_summary": proposal.get("summary"),
                "applied_edits": prepared["applied_edits"],
                "code_diff_path": str(run_dir_path / "code.diff"),
                "overall_status": "failed",
                "failed_stage": "smoke_run",
                "smoke_run": {
                    **smoke_stage_report,
                    "result": smoke_result,
                    "parse_ok": smoke_result is not None,
                },
            }
            _write_json(run_dir_path / "execution_report.json", execution_report)
            return execution_report

    full_result = None
    full_stage_report = None
    if run_full:
        limits = [
            float(value)
            for value in (full_run_timeout_seconds, docker_timeout_seconds)
            if value is not None and float(value) > 0
        ]
        full_log_prefix = run_dir_path / "logs" / "full_run"
        full_proc = _run_subprocess(
            _docker_python_snippet(run_dir_path, full_snippet, extra_mounts=prepared["dataset_mounts"]),
            full_log_prefix,
            check=False,
            timeout_seconds=min(limits) if limits else None,
        )
        full_stage_report = _build_stage_report("full_run", full_proc, full_log_prefix)
        full_result = (
            _parse_prefixed_json(full_proc.stdout, result_prefix)
            if full_stage_report["passed"] else None
        )
        if not full_stage_report["passed"] or full_result is None:
            execution_report = {
                "proposal_summary": proposal.get("summary"),
                "applied_edits": prepared["applied_edits"],
                "code_diff_path": str(run_dir_path / "code.diff"),
                "overall_status": "failed",
                "failed_stage": "full_run",
                "full_run": {
                    **full_stage_report,
                    "result": full_result,
                    "parse_ok": full_result is not None,
                },
            }
            _write_json(run_dir_path / "execution_report.json", execution_report)
            _cleanup_smoke_artifacts(run_dir_path)
            return execution_report

    execution_report = {
        "proposal_summary": proposal.get("summary"),
        "applied_edits": prepared["applied_edits"],
        "overall_status": "passed",
        "failed_stage": None,
    }
    _write_json(run_dir_path / "execution_report.json", execution_report)
    _cleanup_smoke_artifacts(run_dir_path)
    return execution_report


def debug_experiment_code_in_sandbox(
    parent_code_dir: str,
    run_dir: str,
    smoke_num_dates: int = 20,
    run_full: bool = True,
    run_smoke: bool = True,
    protocol_config: Optional[Dict[str, Any]] = None,
    change_scope: object = "M",
    full_run_timeout_seconds: Optional[float] = None,
    docker_timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    return execute_proposed_experiment_in_sandbox(
        proposal={"summary": "Debug existing codebase in sandbox", "edits": []},
        parent_code_dir=parent_code_dir,
        run_dir=run_dir,
        smoke_num_dates=smoke_num_dates,
        run_full=run_full,
        run_smoke=run_smoke,
        protocol_config=protocol_config,
        change_scope=change_scope,
        full_run_timeout_seconds=full_run_timeout_seconds,
        docker_timeout_seconds=docker_timeout_seconds,
    )


def _run_experiment_with_df_in_sandbox(df, run_dir, code_path, protocol_config: Optional[Dict[str, Any]] = None):
    code_path = Path(code_path).resolve()
    config = _load_runtime_experiment_config(code_path, protocol_config=protocol_config)

    _ensure_docker_image_available(DOCKER_IMAGE)

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    x_df_path = run_dir / "input_x.parquet"
    protocol_config_path = run_dir / "protocol_config.runtime.yaml"
    runtime_config_path = run_dir / "config.runtime.yaml"
    aggregated_result_path = run_dir / "aggregated_result.json"
    code_snapshot_root = run_dir / "code_snapshot"
    result_prefix = "RESULT_JSON::"

    df.to_parquet(x_df_path)
    runtime_cfg = copy.deepcopy(config)
    runtime_cfg.setdefault("dataset", {})
    runtime_cfg.setdefault("trainer", {})
    dataset_keys = ["y_path", "w_path"]
    if runtime_cfg["dataset"].get("index_path"):
        dataset_keys.append("index_path")
    dataset_mounts, container_dataset_paths = _build_container_dataset_mapping(
        runtime_cfg,
        include_keys=tuple(dataset_keys),
    )
    runtime_cfg = _rewrite_dataset_paths_for_container(runtime_cfg, container_dataset_paths)
    runtime_cfg["dataset"]["x_path"] = "/workspace/run/input_x.parquet"
    runtime_cfg["trainer"]["outdir"] = "/workspace/run"
    with open(protocol_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_normalise_protocol_config(protocol_config or {}), f, sort_keys=False, allow_unicode=True)
    with open(runtime_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(runtime_cfg, f, sort_keys=False)

    shutil.rmtree(code_snapshot_root, ignore_errors=True)
    _copy_codebase(code_path, code_snapshot_root / code_path.name)
    container_code_root = "/workspace/run/code_snapshot"
    extra_mounts = dataset_mounts
    codebase_module = f"{code_path.name}.run"
    python_snippet = (
        "import importlib,json,sys,yaml; "
        f"sys.path.insert(0, {json.dumps(container_code_root)}); "
        f"run = importlib.import_module({json.dumps(codebase_module)}).run; "
        "cfg = yaml.safe_load(open('/workspace/run/config.runtime.yaml', 'r')); "
        "res = run(cfg); "
        f"print('{result_prefix}' + json.dumps(res, default=str))"
    )
    try:
        proc = _run_subprocess(
            _docker_python_snippet(run_dir, python_snippet, extra_mounts=extra_mounts),
            run_dir / "logs" / "experiment_run",
            check=True,
        )
        parsed = _parse_prefixed_json(proc.stdout, result_prefix)
        aggregated_result = {"train": parsed, "inference": parsed}
        _write_json(aggregated_result_path, aggregated_result)
        return aggregated_result
    finally:
        if x_df_path.exists():
            x_df_path.unlink()


def run_in_sandbox(df, run_dir, code_path, protocol_config: Optional[Dict[str, Any]] = None):
    code_path_obj = Path(code_path).resolve()
    if not (code_path_obj / "run.py").exists() or not (code_path_obj / "config.yaml").exists():
        raise FileNotFoundError(
            "run_in_sandbox now only supports the new experiment layout. "
            f"Expected run.py and config.yaml under: {code_path_obj}"
        )
    return _run_experiment_with_df_in_sandbox(df, run_dir, code_path_obj, protocol_config=protocol_config)
