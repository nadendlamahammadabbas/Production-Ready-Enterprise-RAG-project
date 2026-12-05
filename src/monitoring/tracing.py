"""
OpenTelemetry-compatible distributed tracing helper.

Uses `opentelemetry.trace` when installed, and falls back to an in-process
span recorder so latency spans can always be captured and inspected in tests.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RecordedSpan:
    name: str
    trace_id: str
    span_id: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"


class SpanRecorder:
    def __init__(self) -> None:
        self._spans: list[RecordedSpan] = []
        self._lock = threading.Lock()

    def add(self, span: RecordedSpan) -> None:
        with self._lock:
            self._spans.append(span)

    def recent(self, limit: int = 50) -> list[RecordedSpan]:
        with self._lock:
            return list(self._spans[-limit:])

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


_DEFAULT_RECORDER = SpanRecorder()


def get_span_recorder() -> SpanRecorder:
    return _DEFAULT_RECORDER


@contextmanager
def trace_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Record an OpenTelemetry span (or in-process fallback span)."""
    attrs: dict[str, Any] = dict(attributes or {})
    tid = trace_id or uuid.uuid4().hex
    sid = uuid.uuid4().hex[:16]
    start = time.perf_counter()
    status = "ok"

    otel_cm = None
    try:
        from opentelemetry import trace  # type: ignore[import-not-found]

        tracer = trace.get_tracer("enterprise_rag")
        otel_cm = tracer.start_as_current_span(name, attributes=attrs)
        otel_cm.__enter__()
    except Exception:
        otel_cm = None

    try:
        yield attrs
    except Exception as exc:
        status = f"error:{type(exc).__name__}"
        raise
    finally:
        if otel_cm is not None:
            with suppress(Exception):
                otel_cm.__exit__(None, None, None)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        _DEFAULT_RECORDER.add(
            RecordedSpan(
                name=name,
                trace_id=tid,
                span_id=sid,
                duration_ms=elapsed_ms,
                attributes=attrs,
                status=status,
            )
        )
