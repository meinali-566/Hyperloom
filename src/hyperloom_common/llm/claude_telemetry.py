# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""OpenTelemetry settings for the Claude Code processes Hyperloom starts (opt-in).

Claude Code exports its own spans, log events and metrics over OTLP when its environment says so. With
``HYPERLOOM_OTLP_ENDPOINT`` set, every Claude Code child gets the variables that switch that on and point it at the
endpoint, and a W3C ``TRACEPARENT`` when one is known, so its spans arrive as children of the Hyperloom step that
started it. Unset (the default), nothing is added and a child's environment is what it was.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import quote

from hyperloom_common.env import is_truthy

#: Master switch: the OTLP endpoint Claude Code children export to (``http://host:4318``). Unset: no telemetry.
ENV_OTLP_ENDPOINT = "HYPERLOOM_OTLP_ENDPOINT"
#: ``http/protobuf`` (default), ``http/json`` or ``grpc``.
ENV_OTLP_PROTOCOL = "HYPERLOOM_OTLP_PROTOCOL"
#: Truthy: also export prompts, replies, commands and what they returned. Off by default: those are the session's text.
ENV_OTLP_CONTENT = "HYPERLOOM_OTLP_CONTENT"
#: Extra ``key=value,key=value`` resource attributes for every child (a session id, a run label).
ENV_OTLP_RESOURCE_ATTRIBUTES = "HYPERLOOM_OTLP_RESOURCE_ATTRIBUTES"
#: Request headers the endpoint asks for, ``name=value,name=value`` (``Authorization=Bearer <token>``). A secret:
#: it is handed to the children that export and is never logged.
ENV_OTLP_HEADERS = "HYPERLOOM_OTLP_HEADERS"

TRACEPARENT_ENV = "TRACEPARENT"
_OTEL_RESOURCE_ATTRIBUTES = "OTEL_RESOURCE_ATTRIBUTES"
_DEFAULT_PROTOCOL = "http/protobuf"
# Left as they are in a resource attribute's value; everything else is percent-encoded, as the OTel SDKs decode it.
_SAFE_VALUE_CHARS = "-._~:/@+"

_TRACEPARENT: ContextVar[str | None] = ContextVar("hyperloom_claude_traceparent", default=None)
_provider: Callable[[], str | None] | None = None

__all__ = [
    "ENV_OTLP_CONTENT",
    "ENV_OTLP_ENDPOINT",
    "ENV_OTLP_HEADERS",
    "ENV_OTLP_PROTOCOL",
    "ENV_OTLP_RESOURCE_ATTRIBUTES",
    "TRACEPARENT_ENV",
    "claude_telemetry_env",
    "current_traceparent",
    "format_traceparent",
    "otlp_headers",
    "set_traceparent_provider",
    "telemetry_endpoint",
    "traceparent_scope",
]


def format_traceparent(trace_id: str, span_id: str) -> str:
    """The W3C ``traceparent`` of a sampled span: 32 hex characters of trace id, 16 of span id."""
    return f"00-{trace_id}-{span_id}-01"


@contextmanager
def traceparent_scope(traceparent: str | None) -> Iterator[None]:
    """Name the span the Claude Code children started inside this scope belong under.

    Rides a context variable, so asyncio tasks and ``to_thread`` workers created inside inherit it.
    """
    token = _TRACEPARENT.set(traceparent or None)
    try:
        yield
    finally:
        _TRACEPARENT.reset(token)


def set_traceparent_provider(provider: Callable[[], str | None] | None) -> None:
    """Install (or, with ``None``, remove) the function that names the current step when no scope does.

    The session's own tracing installs one that reads its ledger's ambient span, so a child started anywhere inside
    a recorded step is filed under that step without the call site knowing about tracing.
    """
    global _provider
    _provider = provider


def current_traceparent(env: Mapping[str, str] | None = None) -> str | None:
    """The span a child started now belongs under: the enclosing scope's, else what the installed provider names,
    else this process's own ``TRACEPARENT``.

    The last fallback is what carries the link across a process Hyperloom starts that then starts Claude Code itself.
    """
    scoped = _TRACEPARENT.get()
    if scoped:
        return scoped
    if _provider is not None:
        try:
            provided = _provider()
        except Exception:  # noqa: BLE001 - tracing must never stop the step it describes
            provided = None
        if provided:
            return provided
    source = env if env is not None else os.environ
    return (source.get(TRACEPARENT_ENV) or "").strip() or None


def telemetry_endpoint(env: Mapping[str, str] | None = None) -> str:
    """The configured OTLP endpoint; empty when telemetry is off."""
    source = env if env is not None else os.environ
    return (source.get(ENV_OTLP_ENDPOINT) or "").strip()


def otlp_headers(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The request headers ``HYPERLOOM_OTLP_HEADERS`` names, for the endpoint; empty when it names none.

    The format is the one ``OTEL_EXPORTER_OTLP_HEADERS`` has: pairs separated by commas, name and value by the first
    ``=``. A pair without a name or a value is skipped.
    """
    source = env if env is not None else os.environ
    headers: dict[str, str] = {}
    for item in (source.get(ENV_OTLP_HEADERS) or "").split(","):
        name, sep, value = item.partition("=")
        if sep and name.strip() and value.strip():
            headers[name.strip()] = value.strip()
    return headers


def _resource_attributes(source: Mapping[str, str], own: Mapping[str, str]) -> str:
    """``OTEL_RESOURCE_ATTRIBUTES`` for a child: what the environment already carries, then the extras, then ours."""
    parts = [
        (source.get(_OTEL_RESOURCE_ATTRIBUTES) or "").strip().strip(","),
        (source.get(ENV_OTLP_RESOURCE_ATTRIBUTES) or "").strip().strip(","),
        ",".join(f"{key}={quote(str(value), safe=_SAFE_VALUE_CHARS)}" for key, value in own.items() if value),
    ]
    return ",".join(part for part in parts if part)


def claude_telemetry_env(
    *,
    component: str = "",
    operation: str = "",
    task: str = "",
    traceparent: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The variables to add to a Claude Code child's environment; empty when ``HYPERLOOM_OTLP_ENDPOINT`` is unset.

    Args:
        component: Which part of Hyperloom starts the child (``orchestration``, ``specialist``, ``forge``, ...).
        operation: What the child is started for.
        task: The task the child runs under, when there is one.
        traceparent: The span the child belongs under; :func:`current_traceparent` when omitted.
        env: The environment the settings are read from; ``os.environ`` when omitted.
    """
    source = env if env is not None else os.environ
    endpoint = telemetry_endpoint(source)
    if not endpoint:
        return {}
    out = {
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
        # Spans (interaction, model request, tool) in addition to the log events and metrics.
        "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
        "OTEL_TRACES_EXPORTER": "otlp",
        "OTEL_LOGS_EXPORTER": "otlp",
        "OTEL_METRICS_EXPORTER": "otlp",
        "OTEL_EXPORTER_OTLP_PROTOCOL": (source.get(ENV_OTLP_PROTOCOL) or "").strip() or _DEFAULT_PROTOCOL,
        "OTEL_EXPORTER_OTLP_ENDPOINT": endpoint,
    }
    if headers := (source.get(ENV_OTLP_HEADERS) or "").strip():
        out["OTEL_EXPORTER_OTLP_HEADERS"] = headers
    own = {
        "hyperloom.component": component,
        "hyperloom.operation": operation,
        "hyperloom.task_id": task,
        "hyperloom.claw_session_id": (source.get("CLAW_SESSION_ID") or "").strip(),
    }
    if attributes := _resource_attributes(source, own):
        out[_OTEL_RESOURCE_ATTRIBUTES] = attributes
    parent = traceparent or current_traceparent(source)
    if parent:
        out[TRACEPARENT_ENV] = parent
        # The commands the child runs get the position of the tool call that ran them, not the child's own.
        out["CLAUDE_CODE_PROPAGATE_TRACEPARENT"] = "1"
    if is_truthy(source.get(ENV_OTLP_CONTENT), default=False):
        out.update(
            {
                "OTEL_LOG_USER_PROMPTS": "1",
                "OTEL_LOG_ASSISTANT_RESPONSES": "1",
                "OTEL_LOG_TOOL_DETAILS": "1",
                "OTEL_LOG_TOOL_CONTENT": "1",
                # Claude Code's detailed tracing needs both settings: a model request's span then carries what was
                # new in its input and the text it answered, where otherwise it holds numbers only.
                "ENABLE_BETA_TRACING_DETAILED": "1",
                "BETA_TRACING_ENDPOINT": endpoint,
            }
        )
    return out
