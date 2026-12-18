"""Structured JSON audit logging for cleared enclave compliance (SIEM-ready).

Logs metadata only (request_id, clearance, cited doc_ids, refusal status, latency)
and never logs raw document contents to avoid sensitive-data spillage into logs.
"""

import json
import logging
from datetime import UTC, datetime

audit_logger = logging.getLogger("enclave_rag.audit")


def log_query_event(
    *,
    request_id: str,
    clearance: str,
    provider: str,
    retrieved_doc_ids: list[str],
    top_score: float | None,
    refused: bool,
    refusal_reason: str | None,
    latency_ms: float,
) -> dict[str, object]:
    """Emit a single-line JSON audit record for SIEM ingestion."""
    record: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": "rag_query",
        "request_id": request_id,
        "clearance": clearance,
        "provider": provider,
        "retrieved_doc_ids": retrieved_doc_ids,
        "top_score": top_score,
        "refused": refused,
        "refusal_reason": refusal_reason,
        "latency_ms": latency_ms,
    }
    audit_logger.info(json.dumps(record, sort_keys=True))
    return record
