"""Resilient async LLM client with explicit timeouts and exponential backoff.

Transient failures (429 rate limits, 5xx gateway errors, brief network timeouts)
are retried with bounded exponential backoff + jitter. Permanent 4xx errors fail
immediately so we never waste latency or quota.
"""

import asyncio
import random
from typing import Protocol

import httpx

from enclave_rag.config import Settings

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMUnavailableError(RuntimeError):
    """Raised when the upstream model endpoint cannot be reached after retries."""


class LLMClient(Protocol):
    async def generate(self, prompt: str) -> str: ...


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
        payload = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
        }

        last_error: Exception | None = None
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(url, json=payload)
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        raise httpx.HTTPStatusError(
                            f"Transient upstream status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    text = str(data.get("response", "")).strip()
                    if not text:
                        raise LLMUnavailableError("Model returned an empty response.")
                    return text
                except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                    # Do NOT retry permanent client errors (e.g., 400 Bad Request, 401, 404)
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code not in RETRYABLE_STATUS_CODES
                    ):
                        raise LLMUnavailableError(
                            f"Non-retryable model error: HTTP {exc.response.status_code}"
                        ) from exc

                    last_error = exc
                    if attempt < self.max_retries:
                        # Exponential backoff with small random jitter prevents thundering herds
                        delay = self.base_backoff_seconds * (2**attempt) + random.uniform(0, 0.05)
                        await asyncio.sleep(delay)

        raise LLMUnavailableError(
            f"Upstream LLM unavailable after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error
