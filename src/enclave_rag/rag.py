"""RAG orchestration: embed question -> retrieve top-K chunks -> grounded LLM answer."""

from enclave_rag.llm_client import LLMClient
from enclave_rag.schemas import Citation, QueryRequest
from enclave_rag.vector_store import EmbeddingClient, RetrievedChunk, VectorStore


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
    """Coordinates embedding, vector search, grounded prompting, and citation formatting."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        store: VectorStore,
        llm_client: LLMClient,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.llm_client = llm_client

    async def answer(self, req: QueryRequest) -> tuple[str, list[Citation]]:
        query_vec = await self.embedder.embed(req.question)
        hits = await self.store.search(
            query_vec,
            top_k=req.top_k,
            clearance=req.clearance,
        )

        if not hits:
            return ("No indexed documents matched your query.", [])

        prompt = build_grounded_prompt(req.question, hits)
        answer_text = await self.llm_client.generate(prompt)
        citations = [
            Citation(
                doc_id=h.doc_id,
                title=h.title,
                section=h.section,
                score=round(h.score, 4),
            )
            for h in hits
        ]
        return answer_text, citations
