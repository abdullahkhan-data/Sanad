# syntax=docker/dockerfile:1
#
# Sanad HTTP API image.
#   docker build -t sanad:0.2.0 .
#   docker run --rm -p 127.0.0.1:8000:8000 -e SANAD_LLM_MODEL=qwen2.5:1.5b sanad:0.2.0
#
# Installs the [serve] and [qdrant] extras only. For dense or hybrid retrieval add the [dense]
# extra (pulls PyTorch and sentence-transformers, a much larger image), for example by building
# with --build-arg SANAD_EXTRAS="--extra serve --extra qdrant --extra dense".
#
# The runtime user has a fixed numeric UID (10001) and primary group 0, and every file the app
# needs is group-owned by 0 with group permissions equal to user permissions. This lets the same
# image run under OpenShift's restricted SCC, which assigns an arbitrary UID in group 0.

ARG PYTHON_IMAGE=python:3.12-slim

# uv version must be able to read the lockfile format in uv.lock.
FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

# ---------------------------------------------------------------- build stage
FROM ${PYTHON_IMAGE} AS builder

ARG SANAD_EXTRAS="--extra serve --extra qdrant"

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=python3.12 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first, so source edits do not invalidate this layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project ${SANAD_EXTRAS}

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable ${SANAD_EXTRAS}

# ---------------------------------------------------------------- runtime stage
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="sanad" \
      org.opencontainers.image.description="Arabic RAG trust benchmark and reference pipeline API" \
      org.opencontainers.image.source="https://github.com/abdullahkhan-data/sanad" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    SANAD_PIPELINE_CONFIG=/app/configs/pipeline.yaml \
    SANAD_CORPUS=fixture:mini_ar \
    SANAD_LOG_JSON=1

RUN useradd --uid 10001 --gid 0 --no-create-home --home-dir /app \
        --shell /usr/sbin/nologin sanad

WORKDIR /app
COPY --from=builder --chown=10001:0 /app/.venv /app/.venv
COPY --chown=10001:0 configs /app/configs
RUN chmod -R g=u /app

USER 10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"]

CMD ["sanad", "serve", "--host", "0.0.0.0", "--port", "8000"]
