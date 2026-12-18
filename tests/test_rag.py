"""End-to-end RAG tests using a fast deterministic in-memory vector store."""

import asyncio
import math
from pathlib import Path

from fastapi.testclient import TestClient

from enclave_rag.api import create_app
from enclave_rag.config import Settings
from enclave_rag.ingest import DocumentChunk
from enclave_rag.rag import RAGService, build_grounded_prompt
from enclave_rag.schemas import ClassificationLevel
from enclave_rag.security import allowed_classifications
from enclave_rag.vector_store import RetrievedChunk, index_directory


class KeywordEmbeddingClient:
    """Deterministic bag-of-keywords embedder for zero-network unit tests."""

    VOCAB = ("container", "non-root", "incident", "rca", "audit", "key", "rotation", "egress")

    async def embed(self, text: str) -> list[float]:
        low = text.lower()
        vec = [float(low.count(word)) for word in self.VOCAB]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class InMemoryVectorStore:
    """Minimal cosine-similarity vector store implementing the VectorStore Protocol."""

    def __init__(self) -> None:
        self.items: dict[str, tuple[DocumentChunk, list[float]]] = {}

    async def ensure_collection(self, vector_size: int) -> None:
        assert vector_size > 0

    async def upsert_chunks(
        self, chunks: list[DocumentChunk], vectors: list[list[float]]
    ) -> int:
        for chunk, vec in zip(chunks, vectors, strict=True):
            self.items[chunk.chunk_id] = (chunk, vec)
        return len(chunks)

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 3,
        clearance: ClassificationLevel = "UNCLASS",
    ) -> list[RetrievedChunk]:
        allowed = set(allowed_classifications(clearance))
        scored: list[RetrievedChunk] = []
        for chunk, vec in self.items.values():
            if chunk.classification not in allowed:
                continue
            score = sum(a * b for a, b in zip(query_vector, vec, strict=True))
            scored.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    section=chunk.section,
                    classification=chunk.classification,
                    text=chunk.text,
                    score=max(0.0, min(1.0, score)),
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


class CapturingLLMClient:
    def __init__(self) -> None:
        self.last_prompt: str = ""

    async def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return "Grounded answer citing SOP-CON-001."


def test_end_to_end_index_and_cited_ask() -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    embedder = KeywordEmbeddingClient()
    store = InMemoryVectorStore()
    llm = CapturingLLMClient()

    indexed = asyncio.run(index_directory(docs_dir, embedder, store))
    assert indexed >= 9

    rag = RAGService(embedder=embedder, store=store, llm_client=llm)
    app = create_app(settings=Settings(provider="local"), rag_service=rag)
    client = TestClient(app)

    resp = client.post(
        "/ask",
        json={"question": "Why must containers run as non-root?", "top_k": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["citations"]) == 2
    assert body["citations"][0]["doc_id"] == "SOP-CON-001"
    assert "Non-Root" in body["citations"][0]["section"]
    assert "SOP-CON-001" in llm.last_prompt


def test_build_grounded_prompt_includes_source_metadata() -> None:
    chunk = RetrievedChunk(
        chunk_id="id1",
        doc_id="SOP-INC-002",
        title="Incident SOP",
        section="Audit Logging Requirements",
        classification="CUI",
        text="Retain logs for 365 days.",
        score=0.92,
    )
    prompt = build_grounded_prompt("How long are logs kept?", [chunk])
    assert "[SOP-INC-002 | Audit Logging Requirements | CUI]" in prompt
    assert "Retain logs for 365 days." in prompt
