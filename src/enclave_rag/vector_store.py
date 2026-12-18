"""Local Ollama embeddings + Qdrant Vector DB client and document indexer.

Uses lightweight async `httpx` REST calls (zero heavy gRPC bloat) and clean
Protocol interfaces so unit tests run in milliseconds with an in-memory store.
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from enclave_rag.config import Settings
from enclave_rag.ingest import DocumentChunk, load_directory
from enclave_rag.schemas import ClassificationLevel
from enclave_rag.security import build_qdrant_rbac_filter


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    classification: ClassificationLevel
    text: str
    score: float


class EmbeddingClient(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    async def ensure_collection(self, vector_size: int) -> None: ...
    async def upsert_chunks(
        self, chunks: list[DocumentChunk], vectors: list[list[float]]
    ) -> int: ...
    async def search(
        self,
        query_vector: list[float],
        top_k: int = 3,
        clearance: ClassificationLevel = "UNCLASS",
    ) -> list[RetrievedChunk]: ...


class OllamaEmbeddingClient:
    """Generates dense vector embeddings locally via Ollama (`nomic-embed-text`)."""

    def __init__(self, settings: Settings, *, timeout_seconds: float = 15.0) -> None:
        self.settings = settings
        self.timeout_seconds = timeout_seconds

    async def embed(self, text: str) -> list[float]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/embeddings"
        payload = {"model": self.settings.ollama_embed_model, "prompt": text}
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            vector = resp.json().get("embedding")
            if not isinstance(vector, list) or not vector:
                raise RuntimeError("Ollama returned an empty embedding vector.")
            return [float(v) for v in vector]


class QdrantVectorStore:
    """Minimal async REST client for Qdrant collection management, upsert, and search."""

    def __init__(
        self,
        settings: Settings,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = settings.qdrant_url.rstrip("/")
        self.collection = settings.qdrant_collection
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def ensure_collection(self, vector_size: int) -> None:
        url = f"{self.base_url}/collections/{self.collection}"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            check = await client.get(url)
            if check.status_code == 200:
                return
            resp = await client.put(
                url,
                json={"vectors": {"size": vector_size, "distance": "Cosine"}},
            )
            resp.raise_for_status()

    async def upsert_chunks(
        self, chunks: list[DocumentChunk], vectors: list[list[float]]
    ) -> int:
        if not chunks:
            return 0
        points = [
            {
                "id": c.chunk_id,
                "vector": vec,
                "payload": {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "section": c.section,
                    "classification": c.classification,
                    "text": c.text,
                    "chunk_index": c.chunk_index,
                },
            }
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        url = f"{self.base_url}/collections/{self.collection}/points?wait=true"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.put(url, json={"points": points})
            resp.raise_for_status()
        return len(points)

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 3,
        clearance: ClassificationLevel = "UNCLASS",
    ) -> list[RetrievedChunk]:
        url = f"{self.base_url}/collections/{self.collection}/points/search"
        payload = {
            "vector": query_vector,
            "limit": top_k,
            "with_payload": True,
            "filter": build_qdrant_rbac_filter(clearance),
        }
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            hits = resp.json().get("result", [])

        results: list[RetrievedChunk] = []
        for hit in hits:
            p = hit.get("payload", {})
            results.append(
                RetrievedChunk(
                    chunk_id=str(hit.get("id", "")),
                    doc_id=str(p.get("doc_id", "")),
                    title=str(p.get("title", "")),
                    section=str(p.get("section", "")),
                    classification=p.get("classification", "UNCLASS"),
                    text=str(p.get("text", "")),
                    score=max(0.0, min(1.0, float(hit.get("score", 0.0)))),
                )
            )
        return results


async def index_directory(
    docs_dir: Path,
    embedder: EmbeddingClient,
    store: VectorStore,
) -> int:
    """Load, chunk, embed, and upsert all Markdown documents into the vector store."""
    chunks = load_directory(docs_dir)
    if not chunks:
        return 0
    vectors = [await embedder.embed(f"{c.section}\n{c.text}") for c in chunks]
    await store.ensure_collection(len(vectors[0]))
    return await store.upsert_chunks(chunks, vectors)


if __name__ == "__main__":
    cfg = Settings.from_env()
    docs_path = Path("data/docs")
    count = asyncio.run(
        index_directory(docs_path, OllamaEmbeddingClient(cfg), QdrantVectorStore(cfg))
    )
    print(f"Indexed {count} chunks into Qdrant collection '{cfg.qdrant_collection}'.")
