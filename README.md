# Enclave RAG (`enclave-rag`)

Air-gapped, sovereign Retrieval-Augmented Generation (RAG) API built for cleared and regulated environments — featuring **pre-retrieval RBAC enforcement in Qdrant**, **low-confidence refusal guardrails**, **swappable local/cloud LLM providers**, and **SIEM-ready JSON audit logging**.

## Architecture

```mermaid
flowchart LR
    U[Caller / Auth Middleware] -->|POST /ask + clearance| API[FastAPI + Pydantic v2]
    API --> EMB[Ollama Embeddings<br/>nomic-embed-text]
    EMB --> Q[(Qdrant Vector DB<br/>Pre-Retrieval RBAC Filter)]
    Q -->|Top-K Authorized Chunks| GATE{Confidence Gate<br/>score >= 0.35?}
    GATE -->|No| REFUSE[Refuse Safely<br/>0 LLM Calls]
    GATE -->|Yes| LLM[Swappable LLM Client<br/>PROVIDER=local or cloud]
    LLM --> RESP[Grounded Answer + Citations]
    REFUSE --> AUDIT[SIEM JSON Audit Log<br/>stdout -> Fluent Bit / CloudWatch]
    RESP --> AUDIT
```

## Key Security & Engineering Highlights

- **Pre-Retrieval RBAC (`src/enclave_rag/security.py`):** Clearance (`UNCLASS`, `CUI`, `RESTRICTED`) is enforced inside Qdrant's native payload filter *before* vectors are scored or returned. Unauthorized chunks never enter application memory or the LLM context window, eliminating prompt-injection data leakage.
- **Fail-Closed Defaults (`src/enclave_rag/config.py`):** Defaults to `PROVIDER=local` (zero outbound internet calls) and `clearance="UNCLASS"` (least privilege). `PROVIDER=cloud` fails fast at startup if `CLOUD_API_KEY` is missing.
- **Low-Confidence Refusal Gate (`src/enclave_rag/rag.py`):** Queries that fail to clear `MIN_RETRIEVAL_SCORE` short-circuit with `refused: true` and make **zero LLM calls** to prevent hallucinations.
- **SIEM-Ready Structured Audit Logging (`src/enclave_rag/audit.py`):** Emits single-line JSON metadata (`request_id`, `clearance`, `retrieved_doc_ids`, `refused`, `latency_ms`) to `stdout` without leaking raw document text into logs.
- **Hardened Container & CI (`Dockerfile`, `.github/workflows/ci.yml`):** Multi-stage `uv` build running as non-root `appuser` (UID `10001`), verified on every PR with `ruff`, `pytest` (28 tests), and `docker build`.

> **Production Auth Note:** In this local reference implementation, `clearance` is passed on `QueryRequest` to allow deterministic RBAC testing without an external Identity Provider. In a production enclave, FastAPI / Ingress middleware validates a signed **CAC/PIV mTLS certificate or OIDC/JWT token** against the enclave Root CA / IdP and injects the verified clearance claim server-side.

## Quickstart (Air-Gapped Docker Stack)

```bash
# 1. Start Qdrant, Ollama, and FastAPI on an isolated Docker bridge network
docker compose up -d --build

# 2. Pull local embedding and generation models into Ollama
docker exec enclave-ollama ollama pull nomic-embed-text
docker exec enclave-ollama ollama pull llama3.2:1b

# 3. Ingest and index the sample multi-level SOP documents (UNCLASS / CUI / RESTRICTED)
uv run python -m enclave_rag.vector_store

# 4. Query as UNCLASS (retrieves SOP-CON-001 with citations)
curl -s http://127.0.0.1:8080/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Why must containers run as non-root?", "clearance": "UNCLASS"}'

# 5. Query off-topic (triggers low-confidence refusal with 0 LLM calls)
curl -s http://127.0.0.1:8080/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the best pizza topping in Rome?", "clearance": "UNCLASS"}'
```

## Running Tests & Linting Locally

```bash
uv run ruff check .
uv run pytest -v
```
