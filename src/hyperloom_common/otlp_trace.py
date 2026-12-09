# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A minimal OTLP/HTTP span emitter for Hyperloom's own steps (opt-in, best effort).

Claude Code children export their own spans (:mod:`hyperloom_common.llm.claude_telemetry`). This is the other half:
the spans Hyperloom itself sends, so a session is one trace whose steps hold the Claude Code sessions they started.
Spans go to ``$HYPERLOOM_OTLP_ENDPOINT/v1/traces`` as OTLP JSON from a background thread; standard library only.
Nothing is sent, and nothing is started, unless that endpoint is set.

A failed or slow endpoint never reaches the caller: spans are queued without blocking, a full queue drops, and a
failed request is counted and logged once.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import queue
import secrets
import threading
import time
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any
from urllib.parse import unquote

from hyperloom_common.llm.claude_telemetry import (
    ENV_OTLP_ENDPOINT,
    ENV_OTLP_RESOURCE_ATTRIBUTES,
    TRACEPARENT_ENV,
    current_traceparent,
    format_traceparent,
    otlp_headers,
    traceparent_scope,
)

log = logging.getLogger(__name__)

#: The session's trace id (32 hex). The process that owns the session sets it; the processes it starts inherit it.
ENV_OTLP_TRACE_ID = "HYPERLOOM_OTLP_TRACE_ID"

SERVICE_NAME = "hyperloom"
STATUS_UNSET, STATUS_OK, STATUS_ERROR = 0, 1, 2
_SPAN_KIND_INTERNAL = 1
_QUEUE_MAX = 10_000
_BATCH_MAX = 200
_BATCH_WAIT_SEC = 1.0
_POST_TIMEOUT_SEC = 10.0

__all__ = [
    "ENV_OTLP_TRACE_ID",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_UNSET",
    "SpanHandle",
    "child_process_env",
    "current_trace_id",
    "emit_span",
    "enabled",
    "flush",
    "new_span_id",
    "otlp_span",
    "span_id_for",
    "trace_id_for",
]


def enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether Hyperloom's own spans are sent: an HTTP endpoint is configured."""
    source = env if env is not None else os.environ
    return (source.get(ENV_OTLP_ENDPOINT) or "").strip().lower().startswith(("http://", "https://"))


def new_span_id() -> str:
    """A fresh 16-hex span id."""
    return secrets.token_hex(8)


def span_id_for(key: str) -> str:
    """The span id a named thing maps to, the same in every process that names it."""
    return hashlib.sha256(f"span:{key}".encode()).hexdigest()[:16]


def trace_id_for(seed: str) -> str:
    """The trace id of a session, from its id."""
    return hashlib.sha256(f"hyperloom-otlp:{seed}".encode()).hexdigest()[:32]


def _parse_traceparent(value: str | None) -> tuple[str, str] | None:
    parts = (value or "").strip().split("-")
    if len(parts) == 4 and len(parts[1]) == 32 and len(parts[2]) == 16:
        return parts[1], parts[2]
    return None


def current_trace_id(env: Mapping[str, str] | None = None) -> str | None:
    """The trace the current step belongs to: its traceparent's, else the session's from the environment."""
    source = env if env is not None else os.environ
    parent = _parse_traceparent(current_traceparent(source))
    if parent:
        return parent[0]
    return (source.get(ENV_OTLP_TRACE_ID) or "").strip() or None


def child_process_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """What a Hyperloom process that starts Claude Code itself needs to keep its sessions under the current step.

    Empty when telemetry is off or no step is in scope. Not for Claude Code children: those get
    :func:`~hyperloom_common.llm.claude_telemetry.claude_telemetry_env`.
    """
    source = env if env is not None else os.environ
    if not enabled(source):
        return {}
    parent = current_traceparent(source)
    if not parent:
        return {}
    out = {TRACEPARENT_ENV: parent}
    if trace_id := current_trace_id(source):
        out[ENV_OTLP_TRACE_ID] = trace_id
    return out


def _value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_value(item) for item in value]}}
    return {"stringValue": value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)}


def _attributes(attributes: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [{"key": str(key), "value": _value(value)} for key, value in (attributes or {}).items() if value is not None]


def _resource(env: Mapping[str, str]) -> dict[str, Any]:
    """This process's resource: the service name and the ``key=value`` pairs the environment carries."""
    pairs: dict[str, Any] = {"service.name": SERVICE_NAME}
    for name in ("OTEL_RESOURCE_ATTRIBUTES", ENV_OTLP_RESOURCE_ATTRIBUTES):
        for item in (env.get(name) or "").split(","):
            key, sep, value = item.partition("=")
            if sep and key.strip():
                pairs[key.strip()] = unquote(value.strip())
    return {"attributes": _attributes(pairs)}


def _nanos(seconds: float) -> str:
    return str(int(seconds * 1e9))


class _Emitter:
    """One background sender per process, started by the first span."""

    def __init__(self) -> None:
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=_QUEUE_MAX)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pid: int | None = None
        self.sent = 0
        self.dropped = 0
        self.failed_posts = 0

    def put(self, span: dict[str, Any]) -> None:
        self._ensure_thread()
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            self.dropped += 1

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._pid == os.getpid():
                return
            if self._pid != os.getpid():
                # A forked child has the parent's queue contents but not its thread: start clean.
                self._queue = queue.Queue(maxsize=_QUEUE_MAX)
            self._pid = os.getpid()
            self._thread = threading.Thread(target=self._run, name="hyperloom-otlp", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            batch: list[dict[str, Any]] = []
            try:
                batch.append(self._queue.get(timeout=_BATCH_WAIT_SEC))
            except queue.Empty:
                continue
            deadline = time.monotonic() + _BATCH_WAIT_SEC
            while len(batch) < _BATCH_MAX:
                try:
                    batch.append(self._queue.get(timeout=max(0.0, deadline - time.monotonic())))
                except queue.Empty:
                    break
            try:
                self._post(batch)
            finally:
                # What flush() waits on: a span counts as handed over once its request has returned, either way.
                for _ in batch:
                    self._queue.task_done()

    def _post(self, batch: list[dict[str, Any]]) -> None:
        endpoint = (os.environ.get(ENV_OTLP_ENDPOINT) or "").strip().rstrip("/")
        if not endpoint:
            self.dropped += len(batch)
            return
        body = {
            "resourceSpans": [
                {"resource": _resource(os.environ), "scopeSpans": [{"scope": {"name": SERVICE_NAME}, "spans": batch}]}
            ]
        }
        request = urllib.request.Request(
            f"{endpoint}/v1/traces",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **otlp_headers(os.environ)},
        )
        try:
            with urllib.request.urlopen(request, timeout=_POST_TIMEOUT_SEC):
                self.sent += len(batch)
        except (OSError, ValueError) as exc:
            self.failed_posts += 1
            self.dropped += len(batch)
            if self.failed_posts == 1:
                log.warning(
                    "otlp: sending %d span(s) to %s failed: %r (further failures are counted, not logged)",
                    len(batch),
                    endpoint,
                    exc,
                )

    def flush(self, timeout: float) -> bool:
        """Wait until everything queued has been handed to the endpoint; ``False`` when the wait ran out."""
        if self._thread is None or self._pid != os.getpid():
            return True
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True


_EMITTER = _Emitter()
atexit.register(lambda: _EMITTER.flush(5.0))


def flush(timeout: float = 5.0) -> bool:
    """Wait for the queued spans to be sent (a session's end, a short-lived process's exit)."""
    return _EMITTER.flush(timeout)


def emit_span(
    name: str,
    *,
    trace_id: str,
    span_id: str,
    parent_id: str | None,
    start: float,
    end: float,
    attributes: Mapping[str, Any] | None = None,
    error: str | None = None,
    links: list[tuple[str, str]] | None = None,
) -> None:
    """Queue one finished span. ``start`` / ``end`` are Unix seconds; ``links`` are ``(trace id, span id)`` pairs."""
    if not enabled():
        return
    span: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": _SPAN_KIND_INTERNAL,
        "startTimeUnixNano": _nanos(start),
        "endTimeUnixNano": _nanos(max(end, start)),
        "attributes": _attributes(attributes),
        "status": {"code": STATUS_ERROR, "message": error[:500]} if error else {"code": STATUS_UNSET},
    }
    if parent_id:
        span["parentSpanId"] = parent_id
    if links:
        span["links"] = [{"traceId": link_trace, "spanId": link_span} for link_trace, link_span in links]
    _EMITTER.put(span)


class SpanHandle:
    """An open span: set attributes on it, or mark it failed, before its ``with`` block ends."""

    def __init__(self, trace_id: str, span_id: str) -> None:
        self.trace_id = trace_id
        self.span_id = span_id
        self.attributes: dict[str, Any] = {}
        self.error: str | None = None

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)

    def fail(self, message: str) -> None:
        self.error = message


@contextmanager
def otlp_span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[SpanHandle | None]:
    """Run a step as a span under the current one, and make it the parent of what the step starts.

    Yields ``None`` and does nothing when telemetry is off or no trace is in scope, so a caller needs no check.
    An exception leaves the span marked failed and propagates.
    """
    trace_id = current_trace_id() if enabled() else None
    if not trace_id:
        yield None
        return
    parent = _parse_traceparent(current_traceparent())
    handle = SpanHandle(trace_id, new_span_id())
    handle.attributes.update(attributes or {})
    start = time.time()
    try:
        with traceparent_scope(format_traceparent(trace_id, handle.span_id)):
            yield handle
    except BaseException as exc:
        handle.error = handle.error or f"{type(exc).__name__}: {exc}"
        raise
    finally:
        emit_span(
            name,
            trace_id=trace_id,
            span_id=handle.span_id,
            parent_id=parent[1] if parent and parent[0] == trace_id else None,
            start=start,
            end=time.time(),
            attributes=handle.attributes,
            error=handle.error,
        )
