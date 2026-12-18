"""Security tests for pre-retrieval RBAC filtering in Qdrant and RAGService."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from enclave_rag.api import create_app
from enclave_rag.config import Settings
from enclave_rag.rag import RAGService
from enclave_rag.security import allowed_classifications, build_qdrant_rbac_filter
from enclave_rag.vector_store import QdrantVectorStore, index_directory
from tests.test_rag import CapturingLLMClient, InMemoryVectorStore, KeywordEmbeddingClient


def test_clearance_hierarchy_and_fail_closed() -> None:
    assert allowed_classifications("UNCLASS") == ["UNCLASS"]
    assert allowed_classifications("CUI") == ["UNCLASS", "CUI"]
    assert allowed_classifications("RESTRICTED") == ["UNCLASS", "CUI", "RESTRICTED"]
    with pytest.raises(ValueError, match="fail-closed"):
        allowed_classifications("TOP_SECRET")  # type: ignore[arg-type]


def test_qdrant_search_sends_pre_retrieval_rbac_filter() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"result": []})

    store = QdrantVectorStore(Settings(), transport=httpx.MockTransport(handler))
    asyncio.run(store.search([0.1, 0.2, 0.3], top_k=3, clearance="CUI"))

    assert captured_payload["filter"] == build_qdrant_rbac_filter("CUI")
    assert captured_payload["filter"] == {
        "must": [{"key": "classification", "match": {"any": ["UNCLASS", "CUI"]}}]
    }


def test_unclass_user_cannot_retrieve_restricted_key_rotation_sop() -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    embedder = KeywordEmbeddingClient()
    store = InMemoryVectorStore()
    llm = CapturingLLMClient()
    asyncio.run(index_directory(docs_dir, embedder, store))

    app = create_app(
        settings=Settings(provider="local"),
        rag_service=RAGService(embedder=embedder, store=store, llm_client=llm),
    )
    client = TestClient(app)

    # UNCLASS caller asks directly about RESTRICTED key rotation
    resp_unclass = client.post(
        "/ask",
        json={
            "question": "What is the enclave key rotation schedule and egress policy?",
            "clearance": "UNCLASS",
            "top_k": 3,
        },
    )
    assert resp_unclass.status_code == 200
    unclass_doc_ids = {c["doc_id"] for c in resp_unclass.json()["citations"]}
    assert "SOP-ENC-003" not in unclass_doc_ids
    assert "SOP-INC-002" not in unclass_doc_ids
    assert "RESTRICTED" not in llm.last_prompt

    # RESTRICTED caller asking the exact same question DOES retrieve SOP-ENC-003
    resp_restricted = client.post(
        "/ask",
        json={
            "question": "What is the enclave key rotation schedule and egress policy?",
            "clearance": "RESTRICTED",
            "top_k": 3,
        },
    )
    assert resp_restricted.status_code == 200
    restricted_doc_ids = {c["doc_id"] for c in resp_restricted.json()["citations"]}
    assert "SOP-ENC-003" in restricted_doc_ids
