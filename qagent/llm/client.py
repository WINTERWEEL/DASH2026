



import os
import sys
from pathlib import Path



_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import asyncio
import logging
import time
import json
import re
from typing import Any, Dict, List, Optional, Union
import yaml
import openai
try:
    from google import genai
    from google.genai import types as google_genai_types
except ImportError:
    genai = None
    google_genai_types = None
from qagent.core.manifest import LLMModelConfig
from qagent.llm.base import LLMInterface
from qagent.llm.token_usage import infer_component, record_chat_usage, token_usage_enabled
logger = logging.getLogger(__name__)

DEFAULT_AZURE_OPENAI_BASE_URL = None
DEFAULT_AZURE_OPENAI_API_VERSION = "2024-12-01-preview"


class LLMError(RuntimeError):
    pass


class LLMConfigurationError(LLMError):
    pass


class LLMNonRetryableError(LLMError):
    pass


class LLMAuthenticationError(LLMNonRetryableError):
    pass


class LLMRequestError(LLMNonRetryableError):
    pass


class LLMTransportError(LLMError):
    pass


class LLMResponseFormatError(LLMError):
    pass


def _api_status_code(exc: Exception) -> Optional[int]:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _safe_api_error_message(exc: Exception) -> str:

    status = _api_status_code(exc)
    if status in {401, 403}:
        return (
            f"LLM authentication/access failed (HTTP {status}). Check the configured "
            "credential, project access, and model access."
        )
    message = str(exc)
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "sk-[REDACTED]", message)
    message = re.sub(
        r"(?i)(api[_ -]?key(?:\s+provided)?\s*[:=]\s*)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    return message[:1000]


def _retry_delay_for_error(exc: Exception, fallback_seconds: float) -> float:

    candidates = [max(0.0, float(fallback_seconds))]
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if retry_after is not None:
                candidates.append(float(retry_after))
        except (AttributeError, TypeError, ValueError):
            pass
    match = re.search(
        r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s",
        str(exc),
        flags=re.IGNORECASE,
    )
    if match:
        candidates.append(float(match.group(1)) + 1.0)
    return min(300.0, max(candidates))


def _is_gemini_openai_compatible_endpoint(base_url: Optional[str]) -> bool:

    if not base_url:
        return False
    u = base_url.lower()
    return "generativelanguage.googleapis.com" in u and "openai" in u


def _is_azure_openai_endpoint(base_url: Optional[str]) -> bool:
    if not base_url:
        return False
    u = base_url.lower()
    return "openai.azure.com" in u


def _is_deepseek_endpoint(base_url: Optional[str]) -> bool:
    if not base_url:
        return False
    return "api.deepseek.com" in base_url.lower()


def _supports_reasoning_effort(
    model_name: Optional[str], *, use_deepseek: bool = False
) -> bool:

    m = str(model_name or "").strip().lower()
    if m == "gpt-5.4":
        return True

    if use_deepseek and m.startswith("deepseek"):
        return True
    return False


def _format_google_genai_contents(messages: List[Dict[str, str]]) -> str:
    parts: List[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().upper()
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        parts.append(f"{role}:\n{content}")
    return "\n\n".join(parts).strip()


def get_unique_path(path: Union[str, Path]) -> Path:
    path = Path(path)

    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    i = 1
    while True:
        new_path = parent / f"{stem}_{i}{suffix}"
        if not new_path.exists():
            return new_path
        i += 1



class OpenAILLM(LLMInterface):


    def __init__(
        self,
        model_cfg: Optional[dict] = None,
    ):
        self.model = model_cfg.name
        self.system_message = model_cfg.system_message
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.api_version = model_cfg.api_version
        self.base_url = model_cfg.base_url
        self.retry_delay = model_cfg.retry_delay
        self.api_key = model_cfg.api_key
        self.random_seed = getattr(model_cfg, "random_seed", None)
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)
        self._use_google_genai = _is_gemini_openai_compatible_endpoint(self.base_url)
        self._use_azure_openai = _is_azure_openai_endpoint(self.base_url)
        self._use_deepseek = _is_deepseek_endpoint(self.base_url)
        if self._use_google_genai:
            self.provider_name = "gemini"
        elif self._use_azure_openai:
            self.provider_name = "azure"
        elif self._use_deepseek:
            self.provider_name = "deepseek"
        else:
            self.provider_name = "openai_compatible"




        sdk_max_retries = 0
        if self._use_google_genai:
            if genai is None or google_genai_types is None:
                raise ImportError(
                    "Gemini provider requires the `google-genai` package. "
                    "Install it or switch llm_provider away from 'gemini'."
                )
            self.client = genai.Client(
                api_key=self.api_key,
            )
        elif self._use_azure_openai:
            self.client = openai.AzureOpenAI(
                api_key=self.api_key,
                azure_endpoint=self.base_url,
                api_version=self.api_version,

                max_retries=sdk_max_retries,
            )
        else:
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,

                max_retries=sdk_max_retries,
            )


        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()

        if self.model not in logger._initialized_models:
            if self._use_google_genai:
                provider_name = "Google GenAI"
            elif self._use_azure_openai:
                provider_name = "Azure OpenAI"
            elif self._use_deepseek:
                provider_name = "DeepSeek"
            else:
                provider_name = "OpenAI-compatible"
            logger.info(f"Initialized {provider_name} LLM with model: {self.model}")
            logger._initialized_models.add(self.model)

    async def generate(self, prompt: str, **kwargs) -> str:

        return await self.generate_with_context(
            system_message=self.system_message,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    def preflight(self) -> None:

        timeout = min(float(self.timeout or 30), 30.0)
        asyncio.run(
            self.generate_with_context(
                system_message="You are a connection check.",
                messages=[{"role": "user", "content": "Reply with OK."}],
                max_tokens=1,
                retries=0,
                timeout=timeout,
                component="startup.llm_preflight",
            )
        )

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:

        component = kwargs.pop("component", None)
        if component is None and token_usage_enabled():
            component = infer_component()


        formatted_messages = [{"role": "system", "content": system_message}]
        formatted_messages.extend(messages)




        OPENAI_REASONING_MODEL_PREFIXES = (

            "o1-",
            "o1",
            "o3-",
            "o3",
            "o4-",

            "gpt-5-",
            "gpt-5",

            "gpt-oss-120b",
            "gpt-oss-20b",
        )


        model_lower = str(self.model).lower()
        api_base_lower = (self.base_url or "").lower()

        is_openai_api = (
            api_base_lower.startswith("https://api.openai.com")
            or api_base_lower.startswith("https://eu.api.openai.com")
            or api_base_lower.startswith("https://apac.api.openai.com")
            or api_base_lower.startswith("http://api.openai.com")
            or api_base_lower.startswith("http://eu.api.openai.com")
            or api_base_lower.startswith("http://apac.api.openai.com")
       )

        is_openai_reasoning_model = model_lower.startswith(OPENAI_REASONING_MODEL_PREFIXES)








        if is_openai_reasoning_model:
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None and _supports_reasoning_effort(
                self.model, use_deepseek=self._use_deepseek
            ):
                params["reasoning_effort"] = reasoning_effort
            if "verbosity" in kwargs:
                params["verbosity"] = kwargs["verbosity"]
        else:

            params = {
                "model": self.model,
                "messages": formatted_messages,
                "temperature": kwargs.get("temperature", self.temperature),
                "top_p": kwargs.get("top_p", self.top_p),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }

            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None and _supports_reasoning_effort(
                self.model, use_deepseek=self._use_deepseek
            ):
                params["reasoning_effort"] = reasoning_effort


        if self._use_deepseek and str(self.model).lower().startswith("deepseek-v4"):
            eb = dict(params.get("extra_body") or {})
            eb.setdefault("thinking", {"type": "enabled"})
            params["extra_body"] = eb

        def _maybe_switch_token_param(exc: Exception, p: Dict[str, Any]) -> Optional[Dict[str, Any]]:




            msg = str(exc).lower()
            if "unsupported parameter" not in msg:
                return None


            if "unsupported parameter: 'max_tokens'" in msg and "max_completion_tokens" in msg:
                if "max_tokens" in p and "max_completion_tokens" not in p:
                    p2 = dict(p)
                    p2["max_completion_tokens"] = p2.pop("max_tokens")
                    return p2

                if "max_tokens" in p and "max_completion_tokens" in p:
                    p2 = dict(p)
                    p2.pop("max_tokens", None)
                    return p2


            if "unsupported parameter: 'max_completion_tokens'" in msg and "max_tokens" in msg:
                if "max_completion_tokens" in p and "max_tokens" not in p:
                    p2 = dict(p)
                    p2["max_tokens"] = p2.pop("max_completion_tokens")
                    return p2
                if "max_completion_tokens" in p and "max_tokens" in p:
                    p2 = dict(p)
                    p2.pop("max_completion_tokens", None)
                    return p2

            return None


        seed = kwargs.get("seed", self.random_seed)
        if seed is not None:
            if self._use_google_genai:
                params["seed"] = seed
            else:
                params["seed"] = seed

        def _is_content_filter_violation(exc: Exception) -> bool:

            error_str = str(exc).lower()
            error_repr = repr(exc).lower()

            content_filter_indicators = [
                "responsibleaipolicyviolation",
                "content_filter",
                "jailbreak",
                "content management policy",
                "prompt triggering",
            ]
            return any(indicator in error_str or indicator in error_repr
                      for indicator in content_filter_indicators)


        retries = kwargs.get("retries", self.retries)
        retry_delay = kwargs.get("retry_delay", self.retry_delay)
        timeout = kwargs.get("timeout", self.timeout)

        for attempt in range(retries + 1):
            attempt_started_at = time.perf_counter()
            try:
                response = await asyncio.wait_for(
                    self._call_api(
                        params,
                        component=component,
                        started_at=attempt_started_at,
                    ),
                    timeout=timeout,
                )
                return response
            except asyncio.TimeoutError:
                record_chat_usage(
                    component=component,
                    provider=self.provider_name,
                    model=str(params.get("model") or self.model),
                    messages=params.get("messages", []),
                    duration_seconds=time.perf_counter() - attempt_started_at,
                    status="timeout",
                    error=f"timeout after {timeout}s",
                )
                if attempt < retries:
                    logger.warning(f"Timeout on attempt {attempt + 1}/{retries + 1}. Retrying...")
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with timeout")
                    raise LLMTransportError(
                        f"LLM request timed out after {retries + 1} transport attempts."
                    )
            except Exception as e:
                status_code = _api_status_code(e)
                safe_error = _safe_api_error_message(e)




                if status_code in {401, 403}:
                    record_chat_usage(
                        component=component,
                        provider=self.provider_name,
                        model=str(params.get("model") or self.model),
                        messages=params.get("messages", []),
                        duration_seconds=time.perf_counter() - attempt_started_at,
                        status="authentication_error",
                        error=safe_error,
                    )
                    logger.error(safe_error)
                    raise LLMAuthenticationError(safe_error) from e


                if _is_content_filter_violation(e):
                    safe_error = "LLM provider rejected the prompt due to its content policy."
                    logger.error(safe_error)
                    record_chat_usage(
                        component=component,
                        provider=self.provider_name,
                        model=str(params.get("model") or self.model),
                        messages=params.get("messages", []),
                        duration_seconds=time.perf_counter() - attempt_started_at,
                        status="error",
                        error=safe_error,
                    )
                    raise LLMRequestError(safe_error) from e

                switched = _maybe_switch_token_param(e, params)
                if switched is not None:
                    params = switched
                    logger.warning(
                        "Retrying with adjusted token parameter schema after API rejection: %s",
                        safe_error,
                    )
                    record_chat_usage(
                        component=component,
                        provider=self.provider_name,
                        model=str(params.get("model") or self.model),
                        messages=params.get("messages", []),
                        duration_seconds=time.perf_counter() - attempt_started_at,
                        status="error",
                        error=safe_error,
                    )

                    continue



                if status_code in {400, 404, 422}:
                    record_chat_usage(
                        component=component,
                        provider=self.provider_name,
                        model=str(params.get("model") or self.model),
                        messages=params.get("messages", []),
                        duration_seconds=time.perf_counter() - attempt_started_at,
                        status="request_error",
                        error=safe_error,
                    )
                    logger.error(safe_error)
                    raise LLMRequestError(safe_error) from e

                record_chat_usage(
                    component=component,
                    provider=self.provider_name,
                    model=str(params.get("model") or self.model),
                    messages=params.get("messages", []),
                    duration_seconds=time.perf_counter() - attempt_started_at,
                    status="error",
                    error=safe_error,
                )
                if attempt < retries:
                    wait_seconds = (
                        _retry_delay_for_error(e, retry_delay)
                        if status_code == 429
                        else retry_delay
                    )
                    logger.warning(
                        "Transient LLM error on attempt %d/%d: %s. Retrying in %.1fs...",
                        attempt + 1,
                        retries + 1,
                        safe_error,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    logger.error(
                        "All %d transport attempts failed: %s", retries + 1, safe_error
                    )
                    raise LLMTransportError(
                        f"LLM transport failed after {retries + 1} attempts: {safe_error}"
                    ) from e

    async def _call_api(
        self,
        params: Dict[str, Any],
        component: Optional[str] = None,
        started_at: Optional[float] = None,
    ) -> str:

        if self._use_google_genai:
            return await self._call_google_genai_api(params, component=component, started_at=started_at)


        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, lambda: self.client.chat.completions.create(**params)
        )

        logger = logging.getLogger(__name__)
        logger.debug(f"API parameters: {params}")

        choice0 = response.choices[0]
        msg = getattr(choice0, "message", None)
        content = getattr(msg, "content", "") if msg is not None else ""
        if content is None:
            content = ""



        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict):

                    if "text" in p and isinstance(p["text"], str):
                        parts.append(p["text"])
                else:
                    parts.append(str(p))
            content = "".join(parts).strip()



        if content == "" and msg is not None:
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                try:
                    content = json.dumps([tc.model_dump() for tc in tool_calls], ensure_ascii=False)
                except Exception:
                    content = str(tool_calls)


        if content == "":
            refusal = getattr(msg, "refusal", None) if msg is not None else None
            if isinstance(refusal, str) and refusal.strip():
                content = refusal.strip()
            else:
                try:
                    msg_dump = msg.model_dump() if msg is not None and hasattr(msg, "model_dump") else str(msg)
                    usage_dump = response.usage.model_dump() if hasattr(response, "usage") and hasattr(response.usage, "model_dump") else str(getattr(response, "usage", None))
                    content = json.dumps(
                        {
                            "warning": "Empty message.content from API",
                            "finish_reason": getattr(choice0, "finish_reason", None),
                            "message": msg_dump,
                            "usage": usage_dump,
                        },
                        ensure_ascii=False,
                    )
                except Exception:
                    content = f"Empty message.content from API (finish_reason={getattr(choice0, 'finish_reason', None)})"

        logger.debug(f"API response content: {content}")
        record_chat_usage(
            component=component,
            provider=self.provider_name,
            model=str(getattr(response, "model", None) or params.get("model") or self.model),
            messages=params.get("messages", []),
            output_text=content,
            usage=getattr(response, "usage", None),
            duration_seconds=time.perf_counter() - started_at if started_at is not None else 0.0,
            status="success",
        )
        return content

    async def _call_google_genai_api(
        self,
        params: Dict[str, Any],
        component: Optional[str] = None,
        started_at: Optional[float] = None,
    ) -> str:

        if genai is None or google_genai_types is None:
            raise ImportError("Google GenAI SDK is not available.")
        system_message = ""
        contents_messages: List[Dict[str, str]] = []
        for message in params.get("messages", []):
            if message.get("role") == "system":
                system_message = str(message.get("content", "")).strip()
            else:
                contents_messages.append(message)

        contents = _format_google_genai_contents(contents_messages)
        if not contents:
            contents = ""

        config = google_genai_types.GenerateContentConfig(
            system_instruction=system_message or None,
            temperature=params.get("temperature"),
            top_p=params.get("top_p"),
            max_output_tokens=params.get("max_tokens") or params.get("max_completion_tokens"),
            candidate_count=1,
            seed=params.get("seed"),
        )

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.client.models.generate_content(
                model=params["model"],
                contents=contents,
                config=config,
            ),
        )

        logger = logging.getLogger(__name__)
        logger.debug(f"Google GenAI parameters: {params}")

        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            logger.debug(f"Google GenAI response content: {text}")
            output_text = text.strip()
        else:
            output_text = ""
            candidates = getattr(response, "candidates", None)
            if candidates:
                parts: List[str] = []
                for candidate in candidates:
                    content = getattr(candidate, "content", None)
                    content_parts = getattr(content, "parts", None) if content is not None else None
                    if not content_parts:
                        continue
                    for part in content_parts:
                        part_text = getattr(part, "text", None)
                        if isinstance(part_text, str) and part_text:
                            parts.append(part_text)
                if parts:
                    output_text = "".join(parts).strip()
                    logger.debug(f"Google GenAI response content: {output_text}")

            if not output_text:
                try:
                    dumped = response.model_dump() if hasattr(response, "model_dump") else str(response)
                    output_text = json.dumps(
                        {
                            "warning": "Empty text from Google GenAI API",
                            "response": dumped,
                        },
                        ensure_ascii=False,
                    )
                except Exception:
                    output_text = "Empty text from Google GenAI API"

        record_chat_usage(
            component=component,
            provider=self.provider_name,
            model=str(params.get("model") or self.model),
            messages=params.get("messages", []),
            output_text=output_text,
            usage=getattr(response, "usage_metadata", None),
            duration_seconds=time.perf_counter() - started_at if started_at is not None else 0.0,
            status="success",
        )
        return output_text

def get_llm(config):
    base_url = getattr(config, "base_url", None) or DEFAULT_AZURE_OPENAI_BASE_URL
    api_key = (
        getattr(config, "api_key", None)
        or os.environ.get("AZURE_OPENAI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    api_version = getattr(config, "api_version", None) or DEFAULT_AZURE_OPENAI_API_VERSION
    llm_config = LLMModelConfig(
    name=config.model,
    base_url=base_url,
    api_key=api_key,
    api_version=api_version,
    temperature=config.temperature,
    top_p=config.top_p,
    max_tokens=config.max_tokens,
    timeout=config.timeout,
    retries=config.retries,
    retry_delay=config.retry_delay,
    reasoning_effort=getattr(config, "reasoning_effort", None),
    )
    llm = OpenAILLM(llm_config)
    return llm

def get_llm_response(
    user_message: str,
    system_message: str,
    llm: OpenAILLM,
    max_retries: int = 5,
) -> Any:
















    current_user_message = user_message
    last_error: Optional[json.JSONDecodeError] = None
    last_response = ""

    def _strip_markdown_fences(text: str) -> str:

        import re
        stripped = text.strip()

        match = re.match(r'^```(?:json|python|py)?\s*\n?(.*?)```\s*$', stripped, re.DOTALL)
        if match:
            return match.group(1).strip()
        return stripped

    attempts = max(1, int(max_retries))
    for attempt in range(1, attempts + 1):


        llm_response = asyncio.run(
            llm.generate_with_context(
                system_message=system_message,
                messages=[{"role": "user", "content": current_user_message}],
            )
        )

        cleaned_response = _strip_markdown_fences(llm_response)
        try:
            return json.loads(cleaned_response)
        except json.JSONDecodeError as exc:
            last_error = exc
            last_response = llm_response
            if attempt < attempts:
                error_feedback = (
                    "\n\n[Previous attempt failed with JSON parsing error: "
                    f"{exc}]\n[Previous response (for reference):\n"
                    f"{last_response[:500]}...]\n\nPlease fix the JSON format and "
                    "return a valid JSON response."
                )
                current_user_message = user_message + error_feedback
                logger.warning(
                    "JSON parsing failed on attempt %d/%d. Retrying with format feedback...",
                    attempt,
                    attempts,
                )

    message = f"LLM returned invalid JSON after {attempts} attempts: {last_error}"
    logger.error(message)
    raise LLMResponseFormatError(message)
