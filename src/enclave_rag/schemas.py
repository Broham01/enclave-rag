"""Strict Pydantic v2 request/response contracts for the Enclave RAG API.

Defining explicit schemas at the API boundary prevents malformed inputs from
reaching retrieval/LLM layers and guarantees predictable JSON for callers.
"""

from typing import Literal

from pydantic import BaseModel, Field

ClassificationLevel = Literal["UNCLASS", "CUI", "RESTRICTED"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    provider: str


class Citation(BaseModel):
    doc_id: str
    title: str
    section: str
    score: float = Field(ge=0.0, le=1.0)


class QueryRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
        description="User question to answer strictly from authorized documents.",
    )
    clearance: ClassificationLevel = Field(
        default="UNCLASS",
        description="Simulated caller clearance tier enforced pre-retrieval.",
    )
    top_k: int = Field(default=3, ge=1, le=10)


class AnswerResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    provider: str
    latency_ms: float = Field(ge=0.0)
