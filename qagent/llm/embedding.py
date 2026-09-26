




from __future__ import annotations

import logging
import os
import time
from typing import List, Optional, Tuple, Union

import openai

from qagent.llm.token_usage import infer_component, record_embedding_usage, token_usage_enabled

logger = logging.getLogger(__name__)


M = 1_000_000

DEFAULT_AZURE_OPENAI_ENDPOINT = None
DEFAULT_AZURE_OPENAI_API_VERSION = "2024-02-01"
DEFAULT_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_AZURE_API_KEY = None
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

OPENAI_EMBEDDING_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
]

AZURE_EMBEDDING_MODELS = [
    "azure-text-embedding-3-small",
    "azure-text-embedding-3-large",
]

GEMINI_EMBEDDING_MODELS = [
    "gemini-embedding-001",
    "embedding-001",
    "text-embedding-004",
]

DEEPSEEK_EMBEDDING_MODELS = [
    "deepseek-embedding",
    "text-embedding-v1",
]

OPENAI_EMBEDDING_COSTS = {
    "text-embedding-3-small": 0.02 / M,
    "text-embedding-3-large": 0.13 / M,
}


def _infer_provider(model_name: str, provider: Optional[str] = None) -> str:
    explicit = (provider or os.getenv("EMBEDDING_PROVIDER") or "").strip().lower()
    if explicit in {"azure", "gemini", "openai", "deepseek"}:
        return explicit

    lowered = model_name.strip().lower()
    if lowered.startswith("azure-"):
        return "azure"
    if lowered.startswith("gemini-") or lowered in {
        "embedding-001",
        "text-embedding-004",
    }:
        return "gemini"
    if lowered.startswith("deepseek-") or lowered in {"text-embedding-v1"}:
        return "deepseek"
    return "openai"


def _strip_provider_prefix(model_name: str, provider: str) -> str:
    lowered = model_name.strip().lower()
    if provider == "azure" and lowered.startswith("azure-"):
        return model_name[len("azure-") :]
    if provider == "gemini" and lowered.startswith("gemini-"):

        if "embed" not in lowered:
            maybe_model = model_name[len("gemini-") :]
            if maybe_model:
                return maybe_model
    return model_name


class EmbeddingClient:
    def __init__(
        self,
        model_name: str = "text-embedding-3-large",
        max_retries: int = 3,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        api_version: Optional[str] = None,
    ):
        self.provider = _infer_provider(model_name, provider)
        self.max_retries = max_retries
        self.client, self.model = self._get_client_model(
            model_name=model_name,
            provider=self.provider,
            api_key=api_key,
            base_url=base_url,
            api_version=api_version,
        )

    def _get_client_model(
        self,
        model_name: str,
        provider: str,
        api_key: Optional[str],
        base_url: Optional[str],
        api_version: Optional[str],
    ) -> Tuple[Union[openai.OpenAI, openai.AzureOpenAI], str]:
        model_to_use = _strip_provider_prefix(model_name, provider)
        max_retries = self.max_retries if self.max_retries is not None else 0

        if provider == "azure":
            client = openai.AzureOpenAI(
                api_key=api_key
                or os.getenv("AZURE_OPENAI_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or DEFAULT_AZURE_API_KEY,
                azure_endpoint=base_url
                or os.getenv("AZURE_OPENAI_ENDPOINT")
                or DEFAULT_AZURE_OPENAI_ENDPOINT,
                api_version=api_version
                or os.getenv("AZURE_OPENAI_API_VERSION")
                or DEFAULT_AZURE_OPENAI_API_VERSION,
                max_retries=max_retries,
            )
            return client, model_to_use

        if provider == "gemini":
            client = openai.OpenAI(
                api_key=api_key or os.getenv("GEMINI_API_KEY"),
                base_url=base_url or os.getenv("GEMINI_OPENAI_BASE_URL") or DEFAULT_GEMINI_OPENAI_BASE_URL,
                max_retries=max_retries,
            )
            return client, model_to_use

        if provider == "deepseek":
            client = openai.OpenAI(
                api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
                base_url=base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL,
                max_retries=max_retries,
            )
            return client, model_to_use

        client = openai.OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
            max_retries=max_retries,
        )
        return client, model_to_use

    def get_embedding(
        self, code: Union[str, List[str]]
    ) -> Union[Optional[List[float]], Optional[List[List[float]]]]:
        if isinstance(code, str):
            code = [code]
            single_code = True
        else:
            single_code = False

        request_kwargs = {"model": self.model, "input": code}
        if self.provider not in {"gemini"}:
            request_kwargs["encoding_format"] = "float"
        component = infer_component() if token_usage_enabled() else None

        for attempt in range(self.max_retries):
            started_at = time.perf_counter()
            try:
                response = self.client.embeddings.create(**request_kwargs)
                record_embedding_usage(
                    component=component,
                    provider=self.provider,
                    model=self.model,
                    inputs=code,
                    usage=getattr(response, "usage", None),
                    duration_seconds=time.perf_counter() - started_at,
                    status="success",
                )
                if single_code:
                    return response.data[0].embedding
                return [d.embedding for d in response.data]
            except Exception as e:
                record_embedding_usage(
                    component=component,
                    provider=self.provider,
                    model=self.model,
                    inputs=code,
                    duration_seconds=time.perf_counter() - started_at,
                    status="error",
                    error=str(e),
                )
                logger.info(
                    "Error getting embedding with provider=%s model=%s (Attempt %d/%d): %s",
                    self.provider,
                    self.model,
                    attempt + 1,
                    self.max_retries,
                    e,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                    continue
                logger.error("Failed to get embedding after %d attempts.", self.max_retries)
                return None
