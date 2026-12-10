"""API contract tests and retry/backoff verification for Enclave RAG."""

import asyncio

import httpx
from fastapi.testclient import TestClient

from enclave_rag.api import create_app
from enclave_rag.config import Settings
from enclave_rag.llm_client import LLMUnavailableError, OllamaLLMClient


class FakeLLMClient:
    """Deterministic test double — lets API tests run in milliseconds with zero network."""

    def __init__(self, reply: str | None = None, fail: bool = False) -> None:
        self.reply = reply or "Simulated grounded response."
        self.fail = fail

    async def generate(self, prompt: str) -> str:
        if self.fail:
            raise LLMUnavailableError("Simulated local Ollama offline")
        return f"{self.reply} (prompt_len={len(prompt)})"


def test_health_endpoint_returns_ok_and_local_provider() -> None:
    app = create_app(settings=Settings(provider="local"), llm_client=FakeLLMClient())
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["provider"] == "local"
    assert body["version"] == "0.1.0"


def test_ask_returns_validated_answer_response() -> None:
    app = create_app(
        settings=Settings(provider="local"),
        llm_client=FakeLLMClient(reply="Use non-root containers per STIG."),
    )
    client = TestClient(app)

    resp = client.post(
        "/ask",
        json={"question": "How should containers run?", "clearance": "CUI", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["request_id"]) == 12
    assert "Use non-root containers" in body["answer"]
    assert body["provider"] == "local"
    assert body["refused"] is False
    assert body["latency_ms"] >= 0.0


def test_ask_rejects_invalid_payloads_with_422() -> None:
    app = create_app(settings=Settings(), llm_client=FakeLLMClient())
    client = TestClient(app)

    # Question too short (< 3 chars)
    r1 = client.post("/ask", json={"question": "hi"})
    assert r1.status_code == 422

    # Invalid clearance tier not in Literal["UNCLASS", "CUI", "RESTRICTED"]
    r2 = client.post("/ask", json={"question": "Valid question?", "clearance": "INVALID_TIER"})
    assert r2.status_code == 422

    # top_k out of bounds (> 10)
    r3 = client.post("/ask", json={"question": "Valid question?", "top_k": 99})
    assert r3.status_code == 422


def test_ask_returns_503_when_upstream_llm_unavailable() -> None:
    app = create_app(settings=Settings(), llm_client=FakeLLMClient(fail=True))
    client = TestClient(app)

    resp = client.post("/ask", json={"question": "What is our backup policy?"})
    assert resp.status_code == 503
    assert "Model backend unavailable" in resp.json()["detail"]


def test_ollama_client_retries_transient_503_then_succeeds() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return httpx.Response(503, json={"error": "warming up"})
        return httpx.Response(200, json={"response": "Recovered after retry!"})

    llm = OllamaLLMClient(
        Settings(),
        max_retries=2,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(llm.generate("Ping"))
    assert result == "Recovered after retry!"
    assert attempts["count"] == 3
