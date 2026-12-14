"""Resilient async LLM clients with swappable local vs. cloud providers.

Transient failures (429 rate limits, 5xx gateway errors, brief network timeouts)
are retried with bounded exponential backoff + jitter. Permanent 4xx errors fail
immediately so we never waste latency or quota.
"""

import asyncio
import random
from typing import Any, Protocol

import httpx

from enclave_rag.config import Settings

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMUnavailableError(RuntimeError):
    """Raised when the upstream model endpoint cannot be reached after retries."""


class LLMClient(Protocol):
    async def generate(self, prompt: str) -> str: ...


async def _post_with_retries(
    *,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
    base_backoff_seconds: float = 0.25,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Shared resilient HTTP POST helper for all LLM providers."""
    last_error: Exception | None = None
    async with httpx.AsyncClient(timeout=timeout_seconds, transport=transport) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"Transient upstream status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return dict(resp.json())
            except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                # Do NOT retry permanent client errors (e.g., 400, 401, 403, 404)
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in RETRYABLE_STATUS_CODES
                ):
                    raise LLMUnavailableError(
                        f"Non-retryable model error: HTTP {exc.response.status_code}"
                    ) from exc

                last_error = exc
                if attempt < max_retries:
                    delay = base_backoff_seconds * (2**attempt) + random.uniform(0, 0.05)
                    await asyncio.sleep(delay)

    raise LLMUnavailableError(
        f"Upstream LLM unavailable after {max_retries + 1} attempts: {last_error}"
    ) from last_error


class OllamaLLMClient:
    """Air-gapped local LLM client targeting an enclave-local Ollama server."""

    def __init__(
        self,
        settings: Settings,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._transport = transport

    async def generate(self, prompt: str) -> str:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        data = await _post_with_retries(
            url=url,
            payload={
                "model": self.settings.ollama_model,
                "prompt": prompt,
                "stream": False,
            },
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            base_backoff_seconds=self.base_backoff_seconds,
            transport=self._transport,
        )
        text = str(data.get("response", "")).strip()
        if not text:
            raise LLMUnavailableError("Model returned an empty response.")
        return text


class CloudLLMClient:
    """OpenAI-compatible cloud LLM client (OpenAI, Azure, GovCloud gateways)."""

    def __init__(
        self,
        settings: Settings,
        *,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not settings.cloud_api_key.strip():
            raise ValueError(
                "CLOUD_API_KEY must be set when PROVIDER=cloud (fail-closed security check)."
            )
        self.settings = settings
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._transport = transport

    async def generate(self, prompt: str) -> str:
        url = f"{self.settings.cloud_api_base_url.rstrip('/')}/chat/completions"
        data = await _post_with_retries(
            url=url,
            payload={
                "model": self.settings.cloud_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            },
            headers={"Authorization": f"Bearer {self.settings.cloud_api_key}"},
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            base_backoff_seconds=self.base_backoff_seconds,
            transport=self._transport,
        )
        choices = data.get("choices", [])
        text = str(choices[0]["message"]["content"]).strip() if choices else ""
        if not text:
            raise LLMUnavailableError("Cloud model returned an empty response.")
        return text


def build_llm_client(settings: Settings) -> LLMClient:
    """Provider factory: swaps local vs. cloud LLM via PROVIDER env var."""
    if settings.provider == "local":
        return OllamaLLMClient(settings)
    if settings.provider == "cloud":
        return CloudLLMClient(settings)
    raise ValueError(
        f"Unsupported PROVIDER={settings.provider!r}. Expected 'local' or 'cloud'."
    )
