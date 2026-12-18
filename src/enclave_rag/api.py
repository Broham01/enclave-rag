"""FastAPI application entrypoint for Enclave RAG."""

import time
import uuid

from fastapi import FastAPI, HTTPException

from enclave_rag import __version__
from enclave_rag.audit import log_query_event
from enclave_rag.config import Settings
from enclave_rag.llm_client import LLMClient, LLMUnavailableError, build_llm_client
from enclave_rag.rag import RAGService
from enclave_rag.schemas import AnswerResponse, HealthResponse, QueryRequest
from enclave_rag.vector_store import OllamaEmbeddingClient, QdrantVectorStore


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    rag_service: RAGService | None = None,
) -> FastAPI:
    """App factory enabling clean dependency injection in tests and production."""
    cfg = settings or Settings.from_env()
    direct_llm = llm_client
    rag = rag_service or (
        None
        if direct_llm is not None
        else RAGService(
            embedder=OllamaEmbeddingClient(cfg),
            store=QdrantVectorStore(cfg),
            llm_client=build_llm_client(cfg),
            min_retrieval_score=cfg.min_retrieval_score,
        )
    )

    app = FastAPI(
        title="Enclave RAG",
        version=__version__,
        description="Air-gapped sovereign RAG API with pre-retrieval RBAC and citations.",
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            provider=cfg.provider,
        )

    @app.post("/ask", response_model=AnswerResponse)
    async def ask(req: QueryRequest) -> AnswerResponse:
        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()

        refused = False
        refusal_reason: str | None = None
        top_score: float | None = None

        try:
            if rag is not None:
                result = await rag.answer(req)
                answer_text = result.answer
                citations = result.citations
                refused = result.refused
                refusal_reason = result.refusal_reason
                top_score = result.top_score
            else:
                assert direct_llm is not None
                answer_text = await direct_llm.generate(req.question)
                citations = []
        except (LLMUnavailableError, Exception) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Model backend unavailable (request_id={request_id}): {exc}",
            ) from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        log_query_event(
            request_id=request_id,
            clearance=req.clearance,
            provider=cfg.provider,
            retrieved_doc_ids=sorted({c.doc_id for c in citations}),
            top_score=top_score,
            refused=refused,
            refusal_reason=refusal_reason,
            latency_ms=elapsed_ms,
        )
        return AnswerResponse(
            request_id=request_id,
            answer=answer_text,
            citations=citations,
            refused=refused,
            provider=cfg.provider,
            latency_ms=elapsed_ms,
        )

    return app


app = create_app()
