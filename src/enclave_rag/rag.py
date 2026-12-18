"""RAG orchestration: embed -> RBAC search -> confidence gate -> grounded answer."""

from dataclasses import dataclass

from enclave_rag.llm_client import LLMClient
from enclave_rag.schemas import Citation, QueryRequest
from enclave_rag.vector_store import EmbeddingClient, RetrievedChunk, VectorStore

REFUSAL_MESSAGE = (
    "I cannot answer this question because no authorized documents met the "
    "minimum confidence threshold."
)


@dataclass(frozen=True)
class RAGResult:
    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str | None = None
    top_score: float | None = None


def build_grounded_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build a strict source-grounded prompt so the LLM answers only from retrieved evidence."""
    context_blocks = [
        f"[{c.doc_id} | {c.section} | {c.classification}]\n{c.text}"
        for c in chunks
    ]
    context_str = "\n\n".join(context_blocks)
    return (
        "You are an enclave policy assistant. Answer the user's question using ONLY "
        "the authorized source excerpts below. Cite the doc_id and section in your answer. "
        "If the sources do not contain the answer, say so clearly.\n\n"
        f"SOURCES:\n{context_str}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


class RAGService:
    """Coordinates embedding, RBAC vector search, refusal guardrails, and citations."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        store: VectorStore,
        llm_client: LLMClient,
        *,
        min_retrieval_score: float = 0.35,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.llm_client = llm_client
        self.min_retrieval_score = min_retrieval_score

    async def answer(self, req: QueryRequest) -> RAGResult:
        query_vec = await self.embedder.embed(req.question)
        hits = await self.store.search(
            query_vec,
            top_k=req.top_k,
            clearance=req.clearance,
        )

        top_score = round(hits[0].score, 4) if hits else None
        qualified = [h for h in hits if h.score >= self.min_retrieval_score]

        if not qualified:
            reason = (
                "no_authorized_hits"
                if not hits
                else f"low_confidence (top_score={top_score} < {self.min_retrieval_score})"
            )
            return RAGResult(
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason=reason,
                top_score=top_score,
            )

        prompt = build_grounded_prompt(req.question, qualified)
        answer_text = await self.llm_client.generate(prompt)
        citations = [
            Citation(
                doc_id=h.doc_id,
                title=h.title,
                section=h.section,
                score=round(h.score, 4),
            )
            for h in qualified
        ]
        return RAGResult(
            answer=answer_text,
            citations=citations,
            refused=False,
            top_score=top_score,
        )
