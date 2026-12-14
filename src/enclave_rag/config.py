"""Runtime configuration for Enclave RAG.

Defaults are intentionally air-gap safe (`provider="local"`) so the service
never makes unintended outbound internet calls unless explicitly configured.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_env: str = "development"
    provider: str = "local"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_embed_model: str = "nomic-embed-text"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "enclave_docs"
    min_retrieval_score: float = 0.35

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_env=os.getenv("APP_ENV", "development"),
            provider=os.getenv("PROVIDER", "local"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
            ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "enclave_docs"),
            min_retrieval_score=float(os.getenv("MIN_RETRIEVAL_SCORE", "0.35")),
        )
