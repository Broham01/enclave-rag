"""FastAPI application entrypoint for Enclave RAG."""

import time
import uuid

from fastapi import FastAPI, HTTPException

from enclave_rag import __version__
from enclave_rag.config import Settings
from enclave_rag.llm_client import LLMClient, LLMUnavailableError, OllamaLLMClient
from enclave_rag.schemas import AnswerResponse, HealthResponse, QueryRequest


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """App factory enabling clean dependency injection in tests and production."""
    cfg = settings or Settings.from_env()
    client = llm_client or OllamaLLMClient(cfg)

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

        try:
            answer_text = await client.generate(req.question)
        except LLMUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Model backend unavailable (request_id={request_id}): {exc}",
            ) from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return AnswerResponse(
            request_id=request_id,
            answer=answer_text,
            citations=[],
            refused=False,
            provider=cfg.provider,
            latency_ms=elapsed_ms,
        )

    return app


app = create_app()
