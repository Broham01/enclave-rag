"""Pre-retrieval Role-Based Access Control (RBAC) for Enclave RAG.

Clearance is enforced *inside* the vector database query before any document
chunk is scored or returned. Unauthorized chunks never enter application memory
and never reach the LLM context window — eliminating prompt-injection leakage.
"""

from typing import Any

from enclave_rag.schemas import ClassificationLevel

CLEARANCE_HIERARCHY: dict[ClassificationLevel, tuple[ClassificationLevel, ...]] = {
    "UNCLASS": ("UNCLASS",),
    "CUI": ("UNCLASS", "CUI"),
    "RESTRICTED": ("UNCLASS", "CUI", "RESTRICTED"),
}


def allowed_classifications(clearance: ClassificationLevel) -> list[ClassificationLevel]:
    """Return every document classification tier a caller is authorized to read."""
    if clearance not in CLEARANCE_HIERARCHY:
        raise ValueError(f"Unrecognized clearance tier: {clearance!r} (fail-closed)")
    return list(CLEARANCE_HIERARCHY[clearance])


def build_qdrant_rbac_filter(clearance: ClassificationLevel) -> dict[str, Any]:
    """Build a native Qdrant payload filter restricting search to authorized tiers."""
    return {
        "must": [
            {
                "key": "classification",
                "match": {"any": allowed_classifications(clearance)},
            }
        ]
    }
