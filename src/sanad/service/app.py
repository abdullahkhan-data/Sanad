"""HTTP API for the reference pipeline (``pip install 'sanad[serve]'``).

Endpoints: ``POST /query``, ``GET /healthz`` (liveness), ``GET /readyz`` (index loaded) and
``GET /metrics`` (Prometheus). Configuration comes from environment variables so the same image
runs unchanged in Docker Compose, Kubernetes and OpenShift:

* ``SANAD_PIPELINE_CONFIG``: path to a pipeline YAML (default: built-in BM25 pipeline)
* ``SANAD_CORPUS``: corpus to index at startup, e.g. ``json:/data/corpus.json``
* ``SANAD_LLM_BASE_URL`` / ``SANAD_LLM_MODEL`` / ``SANAD_LLM_API_KEY``: generator endpoint
* ``SANAD_LOG_JSON``: ``1`` (default) for one JSON object per log line
* ``SANAD_API_KEYS``: optional comma-separated API keys. When set, ``POST /query`` requires
  ``Authorization: Bearer <key>`` or ``X-API-Key: <key>`` (compared in constant time). Unset
  (the default, for local development) means no authentication.
* ``SANAD_RATE_LIMIT_PER_MINUTE``: optional per-client limit on ``POST /query`` (token bucket,
  keyed by API key when authentication is on, otherwise by client address). ``0`` (default)
  disables it. The limiter is in memory and per replica; behind a proxy every request shares
  the proxy's address, so production deployments should also rate-limit at the gateway.

Probes (``/healthz``, ``/readyz``) and ``/metrics`` stay unauthenticated so the platform can reach
them; restrict ``/metrics`` with a NetworkPolicy (see ``deploy/k8s/networkpolicy.yaml``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import Depends, FastAPI, HTTPException, Request, Response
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

__all__ = ["QueryRequest", "RateLimiter", "ServiceSettings", "create_app"]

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


class ServiceSettings(BaseModel):
    """Access controls for the API. Both are off by default so local development needs no setup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_keys: tuple[str, ...] = ()
    rate_limit_per_minute: int = Field(default=0, ge=0)

    @classmethod
    def from_env(cls) -> ServiceSettings:
        raw_keys = os.environ.get("SANAD_API_KEYS", "").split(",")
        rate = os.environ.get("SANAD_RATE_LIMIT_PER_MINUTE", "").strip() or "0"
        return cls(
            api_keys=tuple(k.strip() for k in raw_keys if k.strip()),
            rate_limit_per_minute=int(rate),
        )


def _key_matches(candidate: str, keys: tuple[str, ...]) -> bool:
    """Constant-time comparison against every configured key (no early exit on a match)."""
    digest = hashlib.sha256(candidate.encode()).digest()
    matched = False
    for key in keys:
        matched |= hmac.compare_digest(digest, hashlib.sha256(key.encode()).digest())
    return matched


def _presented_key(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return request.headers.get("x-api-key") or None


class RateLimiter:
    """Token bucket per client: ``per_minute`` requests per minute, bursts up to ``per_minute``."""

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ) -> None:
        if per_minute < 1:
            raise ValueError("per_minute must be at least 1")
        self.capacity = float(per_minute)
        self.refill_per_s = per_minute / 60.0
        self._clock = clock
        self._max_clients = max_clients
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def acquire(self, client: str) -> float:
        """Take one token. Returns 0.0 if allowed, else the seconds until a token is available."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
            if tokens >= 1.0:
                self._buckets[client] = (tokens - 1.0, now)
                retry = 0.0
            else:
                self._buckets[client] = (tokens, now)
                retry = (1.0 - tokens) / self.refill_per_s
            excess = len(self._buckets) - self._max_clients
            if excess > 0:
                # Forget the least recently seen clients. A forgotten client starts again with a
                # full bucket, so pruning can only err towards allowing a request.
                by_age = sorted(self._buckets, key=lambda c: self._buckets[c][1])
                for stale in by_age[:excess]:
                    del self._buckets[stale]
        return retry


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
        self.denied = Counter(
            "sanad_denied_total", "Rejected requests", ["reason"], registry=self.registry
        )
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
    settings: ServiceSettings | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build the app. Pass ``pipeline`` (tests) or let it be built at startup from the env.

    ``settings`` defaults to :meth:`ServiceSettings.from_env`; ``clock`` drives the rate limiter.
    """
    configure_logging()
    access = settings if settings is not None else ServiceSettings.from_env()
    limiter = (
        RateLimiter(access.rate_limit_per_minute, clock=clock)
        if access.rate_limit_per_minute
        else None
    )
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
        # Label by route template, never the raw path, so arbitrary URLs cannot create series.
        path = getattr(request.scope.get("route"), "path", "unmatched")
        metrics.requests.labels(path, str(response.status_code)).inc()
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

    def guard_access(request: Request) -> None:
        identity = f"ip:{request.client.host}" if request.client else "ip:unknown"
        if access.api_keys:
            presented = _presented_key(request)
            if presented is None or not _key_matches(presented, access.api_keys):
                metrics.denied.labels("unauthorized").inc()
                raise HTTPException(
                    status_code=401,
                    detail="missing or invalid API key",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            identity = "key:" + hashlib.sha256(presented.encode()).hexdigest()[:16]
        if limiter is not None:
            retry = limiter.acquire(identity)
            if retry > 0:
                metrics.denied.labels("rate_limited").inc()
                raise HTTPException(
                    status_code=429,
                    detail="rate limit exceeded",
                    headers={"Retry-After": str(max(1, math.ceil(retry)))},
                )

    @app.post("/query", dependencies=[Depends(guard_access)])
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
            ("blocked_answer", int(guard.blocked)),
        ):
            if count:
                metrics.guard_flags.labels(kind).inc(count)
        return result.to_dict()

    return app
