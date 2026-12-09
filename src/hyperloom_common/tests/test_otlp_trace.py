# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hyperloom's own OTLP spans: nothing without an endpoint; with one, finished spans arrive, nested as they ran."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from hyperloom_common import otlp_trace
from hyperloom_common.llm.claude_telemetry import (
    ENV_OTLP_ENDPOINT,
    ENV_OTLP_HEADERS,
    current_traceparent,
    format_traceparent,
    traceparent_scope,
)

_TRACE = "a" * 32


class _Collector:
    """An OTLP/HTTP endpoint that keeps what it is sent."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                collector.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def spans(self) -> list[dict[str, Any]]:
        assert otlp_trace.flush(10.0)
        return [
            span
            for body in self.bodies
            for rs in body["resourceSpans"]
            for ss in rs["scopeSpans"]
            for span in ss["spans"]
        ]

    def resources(self) -> list[dict[str, Any]]:
        return [
            {a["key"]: next(iter(a["value"].values())) for a in rs["resource"]["attributes"]}
            for body in self.bodies
            for rs in body["resourceSpans"]
        ]


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Collector]:
    found = _Collector()
    monkeypatch.setenv(ENV_OTLP_ENDPOINT, found.url)
    monkeypatch.delenv("TRACEPARENT", raising=False)
    monkeypatch.delenv(otlp_trace.ENV_OTLP_TRACE_ID, raising=False)
    yield found
    otlp_trace.flush(10.0)
    found.server.shutdown()


def _attrs(span: dict[str, Any]) -> dict[str, Any]:
    return {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}


def test_without_an_endpoint_nothing_is_sent_or_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_OTLP_ENDPOINT, raising=False)
    monkeypatch.setenv(otlp_trace.ENV_OTLP_TRACE_ID, _TRACE)
    assert not otlp_trace.enabled()
    assert otlp_trace.child_process_env() == {}
    with otlp_trace.otlp_span("step") as span:
        assert span is None
        assert current_traceparent({}) is None
    otlp_trace.emit_span("x", trace_id=_TRACE, span_id="b" * 16, parent_id=None, start=1.0, end=2.0)
    assert otlp_trace.flush(0.1)


def test_a_grpc_endpoint_does_not_switch_hyperloom_spans_on() -> None:
    assert not otlp_trace.enabled({ENV_OTLP_ENDPOINT: "collector:4317"})
    assert otlp_trace.enabled({ENV_OTLP_ENDPOINT: "http://collector:4318"})


def test_a_finished_span_arrives_as_otlp_json(collector: _Collector, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYPERLOOM_OTLP_RESOURCE_ATTRIBUTES", "hyperloom.session_id=s%201,hyperloom.mode=sim")
    otlp_trace.emit_span(
        "task · baseline",
        trace_id=_TRACE,
        span_id="b" * 16,
        parent_id="c" * 16,
        start=10.0,
        end=12.5,
        attributes={"tput": 1840.5, "kept": True, "tick": 7, "phases": ["PRELUDE"], "none": None},
        error="failed: boom",
        links=[(_TRACE, "d" * 16)],
    )

    (span,) = collector.spans()
    assert (span["traceId"], span["spanId"], span["parentSpanId"], span["name"]) == (
        _TRACE,
        "b" * 16,
        "c" * 16,
        "task · baseline",
    )
    assert (span["startTimeUnixNano"], span["endTimeUnixNano"]) == ("10000000000", "12500000000")
    assert span["status"] == {"code": otlp_trace.STATUS_ERROR, "message": "failed: boom"}
    assert span["links"] == [{"traceId": _TRACE, "spanId": "d" * 16}]
    by_key = {a["key"]: a["value"] for a in span["attributes"]}
    assert by_key == {
        "tput": {"doubleValue": 1840.5},
        "kept": {"boolValue": True},
        "tick": {"intValue": "7"},
        "phases": {"arrayValue": {"values": [{"stringValue": "PRELUDE"}]}},
    }
    assert collector.resources()[0] == {
        "service.name": "hyperloom",
        "hyperloom.session_id": "s 1",
        "hyperloom.mode": "sim",
    }


def test_steps_nest_and_name_the_parent_of_what_they_start(collector: _Collector) -> None:
    root = format_traceparent(_TRACE, "e" * 16)
    with traceparent_scope(root):
        with otlp_trace.otlp_span("measure", {"kind": "baseline"}) as outer:
            assert outer is not None
            assert current_traceparent({}) == format_traceparent(_TRACE, outer.span_id)
            assert otlp_trace.child_process_env() == {
                "TRACEPARENT": format_traceparent(_TRACE, outer.span_id),
                otlp_trace.ENV_OTLP_TRACE_ID: _TRACE,
            }
            with pytest.raises(ValueError, match="boom"):
                with otlp_trace.otlp_span("bench") as inner:
                    assert inner is not None
                    inner.set(tput=12.0)
                    raise ValueError("boom")
            outer.set(done=True)
        assert current_traceparent({}) == root

    spans = {span["name"]: span for span in collector.spans()}
    assert spans["measure"]["parentSpanId"] == "e" * 16
    assert spans["bench"]["parentSpanId"] == spans["measure"]["spanId"]
    assert spans["bench"]["status"]["code"] == otlp_trace.STATUS_ERROR
    assert "boom" in spans["bench"]["status"]["message"]
    assert _attrs(spans["bench"]) == {"tput": 12.0}
    assert _attrs(spans["measure"]) == {"kind": "baseline", "done": True}


def test_a_step_outside_any_trace_is_not_a_span(collector: _Collector) -> None:
    with otlp_trace.otlp_span("orphan") as span:
        assert span is None
    assert collector.spans() == []


def test_an_unreachable_endpoint_costs_the_caller_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_OTLP_ENDPOINT, "http://127.0.0.1:9")
    otlp_trace.emit_span("x", trace_id=_TRACE, span_id="b" * 16, parent_id=None, start=1.0, end=2.0)
    assert otlp_trace.flush(15.0)


def test_ids_are_stable_and_well_formed() -> None:
    assert otlp_trace.span_id_for("task-1") == otlp_trace.span_id_for("task-1") != otlp_trace.span_id_for("task-2")
    assert len(otlp_trace.span_id_for("x")) == 16
    assert len(otlp_trace.trace_id_for("session")) == 32
    assert len(otlp_trace.new_span_id()) == 16


def test_the_headers_the_endpoint_asks_for_go_with_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []

    class _Reply:
        def __enter__(self) -> "_Reply":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def keep(request: Any, timeout: float = 0.0) -> _Reply:
        sent.append(request)
        return _Reply()

    monkeypatch.setenv(ENV_OTLP_ENDPOINT, "https://collector.example/otlp")
    monkeypatch.setenv(ENV_OTLP_HEADERS, "Authorization=Bearer t0ken, X-Scope = eval ,broken")
    monkeypatch.setattr(otlp_trace.urllib.request, "urlopen", keep)
    otlp_trace.emit_span("step", trace_id=_TRACE, span_id="b" * 16, parent_id=None, start=1.0, end=2.0)
    assert otlp_trace.flush(10.0)

    [request] = sent
    assert request.full_url == "https://collector.example/otlp/v1/traces"
    assert request.get_header("Authorization") == "Bearer t0ken" and request.get_header("X-scope") == "eval"
    assert request.get_header("Content-type") == "application/json"
