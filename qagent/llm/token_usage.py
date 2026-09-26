
from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import threading
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)


IGNORED_COMPONENT_MODULES = {
    "qagent.llm.client",
    "qagent.llm.embedding",
    "qagent.llm.token_usage",
}


def _utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_json_size(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    try:
        return len(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return len(str(value))


def _rough_token_count(text_or_chars: Any) -> int:
    if isinstance(text_or_chars, int):
        char_count = max(0, text_or_chars)
    else:
        char_count = _safe_json_size(text_or_chars)
    return int(math.ceil(char_count / 4.0)) if char_count else 0


def _plain_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
            return dumped if isinstance(dumped, dict) else {}
        except Exception:
            return {}
    if hasattr(value, "to_dict"):
        try:
            dumped = value.to_dict()
            return dumped if isinstance(dumped, dict) else {}
        except Exception:
            return {}
    payload: Dict[str, Any] = {}
    for name in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "cached_content_token_count",
    ):
        if hasattr(value, name):
            payload[name] = getattr(value, name)
    return payload


def _int_or_none(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _usage_value(usage: Dict[str, Any], *names: str) -> Optional[int]:
    for name in names:
        value = _int_or_none(usage.get(name))
        if value is not None:
            return value
    return None


def _cached_token_count(usage: Dict[str, Any]) -> Optional[int]:
    for key in ("prompt_tokens_details", "input_token_details"):
        details = usage.get(key)
        if isinstance(details, dict):
            value = _int_or_none(details.get("cached_tokens"))
            if value is not None:
                return value
    return _usage_value(usage, "cached_content_token_count")


def _compact_component(module_name: str, function_name: str) -> str:
    if module_name.startswith("qagent.llm."):
        return module_name.removeprefix("qagent.llm.")
    if module_name.startswith("qagent."):
        return module_name.removeprefix("qagent.")
    if module_name:
        return module_name
    return function_name or "unknown"


def infer_component() -> str:

    for frame_info in inspect.stack()[2:]:
        module = inspect.getmodule(frame_info.frame)
        module_name = module.__name__ if module is not None else ""
        if module_name in IGNORED_COMPONENT_MODULES:
            continue
        if module_name.startswith("qagent."):
            return _compact_component(module_name, frame_info.function)
    for frame_info in inspect.stack()[2:]:
        module = inspect.getmodule(frame_info.frame)
        module_name = module.__name__ if module is not None else ""
        if module_name:
            return _compact_component(module_name, frame_info.function)
    return "unknown"


class TokenUsageTracker:
    def __init__(self) -> None:
        self.enabled = False
        self.output_dir: Optional[Path] = None
        self.events_path: Optional[Path] = None
        self.summary_path: Optional[Path] = None
        self.started_at: Optional[str] = None
        self._lock = threading.RLock()
        self._counter = 0
        self._totals: Dict[str, Any] = self._empty_bucket()
        self._by_component: Dict[str, Dict[str, Any]] = defaultdict(self._empty_bucket)
        self._by_api_type: Dict[str, Dict[str, Any]] = defaultdict(self._empty_bucket)
        self._by_model: Dict[str, Dict[str, Any]] = defaultdict(self._empty_bucket)
        self._by_component_model: Dict[str, Dict[str, Any]] = defaultdict(self._empty_bucket)

    @staticmethod
    def _empty_bucket() -> Dict[str, Any]:
        return {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "input_chars": 0,
            "output_chars": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "attempted_prompt_tokens_estimate": 0,
            "api_reported_call_count": 0,
            "estimated_call_count": 0,
            "unavailable_usage_call_count": 0,
            "duration_seconds": 0.0,
        }

    def configure(self, enabled: bool, output_dir: Optional[str], reset: bool = True) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            self.output_dir = None
            self.events_path = None
            self.summary_path = None
            self.started_at = _utc_timestamp() if self.enabled else None
            self._counter = 0
            self._totals = self._empty_bucket()
            self._by_component = defaultdict(self._empty_bucket)
            self._by_api_type = defaultdict(self._empty_bucket)
            self._by_model = defaultdict(self._empty_bucket)
            self._by_component_model = defaultdict(self._empty_bucket)

            if not self.enabled:
                return
            if not output_dir:
                logger.warning("Token counting requested but output_dir is missing; disabling token tracker.")
                self.enabled = False
                return

            try:
                root = Path(output_dir).resolve() / "token_usage"
                root.mkdir(parents=True, exist_ok=True)
                self.output_dir = root
                self.events_path = root / "events.jsonl"
                self.summary_path = root / "summary.json"
                if reset:
                    self.events_path.write_text("", encoding="utf-8")
                    self.summary_path.write_text("", encoding="utf-8")
                elif self.events_path.exists():
                    with self.events_path.open("r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                event = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            self._counter = max(self._counter, int(event.get("event_id") or 0))
                            self._update_summary_locked(event)
                else:
                    self.events_path.touch()
                self._flush_summary_locked()
            except Exception as exc:
                logger.warning("Failed to initialize token tracker under %s: %s", output_dir, exc)
                self.enabled = False

    def record(self, event: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._lock:
            if not self.enabled or self.events_path is None:
                return
            self._counter += 1
            payload = {
                "event_id": self._counter,
                "timestamp": _utc_timestamp(),
                **event,
            }
            self._update_summary_locked(payload)
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            self._flush_summary_locked()

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "started_at": self.started_at,
                "updated_at": _utc_timestamp() if self.started_at else None,
                "events_path": str(self.events_path) if self.events_path else None,
                "summary_path": str(self.summary_path) if self.summary_path else None,
                "total": deepcopy(self._totals),
                "by_component": deepcopy(dict(self._by_component)),
                "by_api_type": deepcopy(dict(self._by_api_type)),
                "by_model": deepcopy(dict(self._by_model)),
                "by_component_model": deepcopy(dict(self._by_component_model)),
            }

    def flush_summary(self) -> Dict[str, Any]:
        with self._lock:
            self._flush_summary_locked()
            return self.summary()

    def _update_summary_locked(self, event: Dict[str, Any]) -> None:
        buckets = [
            self._totals,
            self._by_component[event.get("component") or "unknown"],
            self._by_api_type[event.get("api_type") or "unknown"],
            self._by_model[f"{event.get('provider') or 'unknown'}::{event.get('model') or 'unknown'}"],
            self._by_component_model[
                "::".join(
                    [
                        str(event.get("component") or "unknown"),
                        str(event.get("api_type") or "unknown"),
                        str(event.get("provider") or "unknown"),
                        str(event.get("model") or "unknown"),
                    ]
                )
            ],
        ]
        status = str(event.get("status") or "success")
        for bucket in buckets:
            bucket["call_count"] += 1
            if status == "success":
                bucket["success_count"] += 1
            else:
                bucket["error_count"] += 1
            bucket["input_chars"] += int(event.get("input_chars") or 0)
            bucket["output_chars"] += int(event.get("output_chars") or 0)
            bucket["prompt_tokens"] += int(event.get("prompt_tokens") or 0)
            bucket["completion_tokens"] += int(event.get("completion_tokens") or 0)
            bucket["total_tokens"] += int(event.get("total_tokens") or 0)
            bucket["cached_tokens"] += int(event.get("cached_tokens") or 0)
            bucket["attempted_prompt_tokens_estimate"] += int(
                event.get("attempted_prompt_tokens_estimate") or 0
            )
            bucket["duration_seconds"] += float(event.get("duration_seconds") or 0.0)
            if event.get("usage_source") == "api":
                bucket["api_reported_call_count"] += 1
            elif event.get("usage_source") == "estimated":
                bucket["estimated_call_count"] += 1
            else:
                bucket["unavailable_usage_call_count"] += 1

    def _flush_summary_locked(self) -> None:
        if not self.enabled or self.summary_path is None:
            return
        payload = self.summary()
        with self.summary_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


_TRACKER = TokenUsageTracker()


def configure_token_usage(enabled: bool, output_dir: Optional[str], reset: bool = True) -> None:
    _TRACKER.configure(enabled=enabled, output_dir=output_dir, reset=reset)


def token_usage_enabled() -> bool:
    return bool(_TRACKER.enabled)


def get_token_usage_summary() -> Dict[str, Any]:
    return _TRACKER.summary()


def flush_token_usage_summary() -> Dict[str, Any]:
    return _TRACKER.flush_summary()


def _messages_input_chars(messages: Iterable[Dict[str, Any]]) -> int:
    return sum(_safe_json_size(message.get("content", "")) for message in messages)


def _redact_error(error: Any) -> str:
    message = str(error)
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "sk-[REDACTED]", message)
    message = re.sub(
        r"(?i)(api[_ -]?key(?:\s+provided)?\s*[:=]\s*)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    return message[:1000]


def record_chat_usage(
    *,
    component: Optional[str],
    provider: str,
    model: str,
    messages: List[Dict[str, Any]],
    output_text: str = "",
    usage: Optional[Any] = None,
    duration_seconds: float = 0.0,
    status: str = "success",
    error: Optional[str] = None,
) -> None:
    if not token_usage_enabled():
        return
    usage_dict = _plain_dict(usage)
    input_chars = _messages_input_chars(messages)
    output_chars = _safe_json_size(output_text)
    prompt_tokens = _usage_value(usage_dict, "prompt_tokens", "input_tokens", "prompt_token_count")
    completion_tokens = _usage_value(
        usage_dict,
        "completion_tokens",
        "output_tokens",
        "candidates_token_count",
    )
    total_tokens = _usage_value(usage_dict, "total_tokens", "total_token_count")
    cached_tokens = _cached_token_count(usage_dict) or 0
    has_api_usage = total_tokens is not None or prompt_tokens is not None
    attempted_prompt_tokens_estimate = _rough_token_count(input_chars)
    usage_unavailable = status != "success" and not has_api_usage
    if usage_unavailable:


        usage_source = "unavailable_error"
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cached_tokens = 0
    else:
        usage_source = "api" if has_api_usage else "estimated"
        if prompt_tokens is None:
            prompt_tokens = attempted_prompt_tokens_estimate
        if completion_tokens is None:
            completion_tokens = _rough_token_count(output_chars)
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens
    event = {
        "api_type": "chat_completion",
        "component": component or infer_component(),
        "provider": provider,
        "model": model,
        "status": status,
        "usage_source": usage_source,
        "input_chars": input_chars,
        "output_chars": output_chars,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "attempted_prompt_tokens_estimate": attempted_prompt_tokens_estimate,
        "duration_seconds": round(float(duration_seconds or 0.0), 6),
    }
    if error:
        event["error"] = _redact_error(error)
    _TRACKER.record(event)


def record_embedding_usage(
    *,
    component: Optional[str],
    provider: str,
    model: str,
    inputs: List[str],
    usage: Optional[Any] = None,
    duration_seconds: float = 0.0,
    status: str = "success",
    error: Optional[str] = None,
) -> None:
    if not token_usage_enabled():
        return
    usage_dict = _plain_dict(usage)
    input_chars = sum(_safe_json_size(item) for item in inputs)
    prompt_tokens = _usage_value(usage_dict, "prompt_tokens", "input_tokens", "prompt_token_count")
    total_tokens = _usage_value(usage_dict, "total_tokens", "total_token_count")
    has_api_usage = total_tokens is not None or prompt_tokens is not None
    attempted_prompt_tokens_estimate = _rough_token_count(input_chars)
    usage_unavailable = status != "success" and not has_api_usage
    if usage_unavailable:
        usage_source = "unavailable_error"
        prompt_tokens = 0
        total_tokens = 0
    else:
        usage_source = "api" if has_api_usage else "estimated"
        if prompt_tokens is None:
            prompt_tokens = attempted_prompt_tokens_estimate
        if total_tokens is None:
            total_tokens = prompt_tokens
    event = {
        "api_type": "embedding",
        "component": component or infer_component(),
        "provider": provider,
        "model": model,
        "status": status,
        "usage_source": usage_source,
        "input_count": len(inputs),
        "input_chars": input_chars,
        "output_chars": 0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": total_tokens,
        "cached_tokens": 0,
        "attempted_prompt_tokens_estimate": attempted_prompt_tokens_estimate,
        "duration_seconds": round(float(duration_seconds or 0.0), 6),
    }
    if error:
        event["error"] = _redact_error(error)
    _TRACKER.record(event)
