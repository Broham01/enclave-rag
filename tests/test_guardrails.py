"""Tests for low-confidence refusal guardrails and structured JSON audit logging."""

import asyncio
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from enclave_rag.api import create_app
from enclave_rag.config import Settings
from enclave_rag.rag import RAGService
from enclave_rag.vector_store import index_directory
from tests.test_rag import InMemoryVectorStore, KeywordEmbeddingClient


class CountingLLMClient:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        return "Grounded answer."


def test_low_confidence_query_is_refused_without_calling_llm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    embedder = KeywordEmbeddingClient()
    store = InMemoryVectorStore()
    llm = CountingLLMClient()
    asyncio.run(index_directory(docs_dir, embedder, store))

    rag = RAGService(embedder=embedder, store=store, llm_client=llm, min_retrieval_score=0.35)
    app = create_app(settings=Settings(provider="local"), rag_service=rag)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="enclave_rag.audit"):
        resp = client.post(
            "/ask",
            json={"question": "What is the best pizza topping in Rome?", "clearance": "UNCLASS"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["citations"] == []
    assert llm.calls == 0

    # Verify SIEM-ready JSON audit log was emitted
    assert len(caplog.records) == 1
    audit_record = json.loads(caplog.records[0].message)
    assert audit_record["event"] == "rag_query"
    assert audit_record["clearance"] == "UNCLASS"
    assert audit_record["refused"] is True
    assert audit_record["retrieved_doc_ids"] == []
    assert "low_confidence" in audit_record["refusal_reason"]


def test_high_confidence_query_answers_and_logs_cited_doc_ids(
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    embedder = KeywordEmbeddingClient()
    store = InMemoryVectorStore()
    llm = CountingLLMClient()
    asyncio.run(index_directory(docs_dir, embedder, store))

    rag = RAGService(embedder=embedder, store=store, llm_client=llm, min_retrieval_score=0.35)
    app = create_app(settings=Settings(provider="local"), rag_service=rag)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="enclave_rag.audit"):
        resp = client.post(
            "/ask",
            json={"question": "Why must containers run as non-root?", "clearance": "UNCLASS"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert llm.calls == 1
    assert len(body["citations"]) >= 1

    audit_record = json.loads(caplog.records[0].message)
    assert audit_record["refused"] is False
    assert "SOP-CON-001" in audit_record["retrieved_doc_ids"]
