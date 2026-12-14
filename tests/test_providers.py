"""Unit tests for the swappable local vs. cloud LLM provider factory."""

import asyncio

import httpx
import pytest

from enclave_rag.config import Settings
from enclave_rag.llm_client import CloudLLMClient, OllamaLLMClient, build_llm_client


def test_factory_defaults_to_local_ollama() -> None:
    client = build_llm_client(Settings())
    assert isinstance(client, OllamaLLMClient)


def test_factory_selects_cloud_when_configured() -> None:
    cfg = Settings(provider="cloud", cloud_api_key="test-key-123")
    client = build_llm_client(cfg)
    assert isinstance(client, CloudLLMClient)


def test_factory_fails_closed_when_cloud_key_missing() -> None:
    cfg = Settings(provider="cloud", cloud_api_key="")
    with pytest.raises(ValueError, match="CLOUD_API_KEY"):
        build_llm_client(cfg)


def test_factory_rejects_unknown_provider() -> None:
    cfg = Settings(provider="unknown-vendor")
    with pytest.raises(ValueError, match="Unsupported PROVIDER"):
        build_llm_client(cfg)


def test_cloud_client_sends_bearer_token_and_retries_429() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers["Authorization"] == "Bearer secret-token"
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Grounded cloud answer."}}]},
        )

    cfg = Settings(provider="cloud", cloud_api_key="secret-token")
    client = CloudLLMClient(
        cfg,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(client.generate("Summarize SOP-001"))

    assert attempts == 2
    assert result == "Grounded cloud answer."
