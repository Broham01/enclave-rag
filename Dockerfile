# ---------- Stage 1: Builder (installs locked production deps only) ----------
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Copy lockfile & project metadata first so Docker caches dependency layers
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy source and install the enclave-rag package cleanly into .venv
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


# ---------- Stage 2: Minimal Non-Root Runtime ----------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Create a dedicated unprivileged user (FedRAMP / STIG non-root best practice)
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

WORKDIR /app

# Copy ONLY the built virtualenv from the builder stage (no uv, no build tools, no dev deps)
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "enclave_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
