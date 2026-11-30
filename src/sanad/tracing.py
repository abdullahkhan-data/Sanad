"""OpenTelemetry-ready tracing hook.

If the ``opentelemetry-api`` package is installed (and an SDK/exporter configured by the
deployment), :func:`span` emits real spans; otherwise it is a no-op with negligible overhead.
Sanad never configures exporters itself, so no telemetry leaves the host unless the operator
sets it up.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

__all__ = ["span"]

try:  # pragma: no cover - depends on the environment
    from opentelemetry import trace as _trace

    _tracer: Any = _trace.get_tracer("sanad")
except ImportError:
    _tracer = None


@contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[None]:
    if _tracer is None:
        yield
        return
    with _tracer.start_as_current_span(name, attributes=dict(attributes or {})):  # pragma: no cover
        yield
