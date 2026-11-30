"""HTTP API for the reference pipeline (``pip install 'sanad[serve]'``).

Endpoints: ``POST /query``, ``GET /healthz`` (liveness), ``GET /readyz`` (index loaded) and
``GET /metrics`` (Prometheus). Configuration comes from environment variables so the same image
runs unchanged in Docker Compose, Kubernetes and OpenShift:

* ``SANAD_PIPELINE_CONFIG``: path to a pipeline YAML (default: built-in BM25 pipeline)
* ``SANAD_CORPUS``: corpus to index at startup, e.g. ``json:/data/corpus.json``
* ``SANAD_LLM_BASE_URL`` / ``SANAD_LLM_MODEL`` / ``SANAD_LLM_API_KEY``: generator endpoint
* ``SANAD_LOG_JSON``: ``1`` (default) for one JSON object per log line
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from sanad import __version__
from sanad.data.loaders import DatasetConfig, load_dataset
from sanad.llm.client import LLMError, OpenAICompatibleClient
from sanad.pipeline.rag import PipelineConfig, RagPipeline, build_pipeline

__all__ = ["QueryRequest", "create_app"]

log = logging.getLogger("sanad.service")


class JsonFormatter(logging.Formatter):
    """One JSON object per line; never logs question text (it may contain personal data)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> None:
    if os.environ.get("SANAD_LOG_JSON", "1") != "1":
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.environ.get("SANAD_LOG_LEVEL", "INFO"))


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "sanad_requests_total", "HTTP requests", ["path", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "sanad_stage_seconds", "Pipeline stage latency", ["stage"], registry=self.registry
        )
        self.refusals = Counter("sanad_refusals_total", "Refused answers", registry=self.registry)
        self.guard_flags = Counter(
            "sanad_guard_flags_total", "Guardrail findings", ["kind"], registry=self.registry
        )


def _load_pipeline() -> RagPipeline:  # pragma: no cover - exercised by deployments, not tests
    path = os.environ.get("SANAD_PIPELINE_CONFIG")
    config = (
        PipelineConfig.model_validate(yaml.safe_load(Path(path).read_text("utf-8")))
        if path
        else PipelineConfig()
    )
    client = OpenAICompatibleClient.from_config(config.llm)
    pipeline = build_pipeline(config, client)
    corpus = os.environ.get("SANAD_CORPUS", "fixture:mini_ar")
    n = pipeline.index(load_dataset(DatasetConfig(name=corpus)).passages, config.chunker)
    log.info("index ready", extra={"fields": {"chunks": n, "corpus": corpus.split(":")[0]}})
    return pipeline


def create_app(
    pipeline: RagPipeline | None = None,
    *,
    loader: Callable[[], RagPipeline] = _load_pipeline,
) -> FastAPI:
    """Build the app. Pass ``pipeline`` (tests) or let it be built at startup from the env."""
    configure_logging()
    metrics = Metrics()
    state: dict[str, RagPipeline] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["pipeline"] = pipeline if pipeline is not None else loader()
        yield
        state.clear()

    app = FastAPI(title="Sanad RAG API", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        metrics.requests.labels(request.url.path, str(response.status_code)).inc()
        log.info(
            "request",
            extra={
                "fields": {
                    "request_id": request_id,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                }
            },
        )
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        ready = "pipeline" in state and bool(state["pipeline"].chunks)
        if not ready:
            raise HTTPException(status_code=503, detail="index not loaded")
        return {"status": "ready", "chunks": len(state["pipeline"].chunks)}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/query")
    def query(body: QueryRequest) -> dict[str, Any]:
        try:
            result = state["pipeline"].answer(body.question)
        except LLMError as exc:
            log.warning("llm unavailable", extra={"fields": {"error": str(exc)[:200]}})
            raise HTTPException(status_code=503, detail="generator unavailable") from exc
        for stage, ms in result.timings_ms.items():
            metrics.latency.labels(stage).observe(ms / 1000)
        if result.refused:
            metrics.refusals.inc()
        guard = result.guard
        for kind, count in (
            ("query_flagged", int(guard.query_flagged)),
            ("dropped_chunk", len(guard.dropped_chunks)),
            ("invalid_citation", len(guard.invalid_citations)),
            ("ungrounded_sentence", len(guard.ungrounded_sentences)),
        ):
            if count:
                metrics.guard_flags.labels(kind).inc(count)
        return result.to_dict()

    return app
