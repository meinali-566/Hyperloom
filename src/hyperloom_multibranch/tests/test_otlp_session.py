# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A multi-branch session sent as one OTLP trace: nothing without an endpoint; with one, the skeleton's session
arrives as a root, its phases, its branches, their tests with each round's metrics and each judgement, and the
scheduler's decisions, every span under a parent that was sent too."""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom_common import otlp_trace
from hyperloom_common.llm.claude_telemetry import ENV_OTLP_ENDPOINT, ENV_OTLP_RESOURCE_ATTRIBUTES, current_traceparent
from hyperloom_multibranch import otlp_session
from hyperloom_multibranch.scheduling import llm
from hyperloom_multibranch.scheduling.session_types import SessionStopReason
from hyperloom_multibranch.specialist.backends.base import MESSAGES, SingleCall

# The skeleton's stage and the fixtures its sessions need; pytest applies the autouse ones to this module too.
from hyperloom_multibranch.tests.test_skeleton import (  # noqa: F401 - fixtures are used by name
    JUDGE_TOKENS,
    JUDGE_USD,
    WORKLOAD,
    _script,
    _stage,
    framework,
    no_branch_grace,
    no_knowledge_targets,
)


class _Collector:
    """An OTLP/HTTP endpoint that keeps the spans it is sent, flat, with their attributes as a dict."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.resources: list[dict[str, Any]] = []
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                for resource in body["resourceSpans"]:
                    collector.resources.append(_attributes(resource["resource"]["attributes"]))
                    for scope in resource["scopeSpans"]:
                        for span in scope["spans"]:
                            collector.spans.append({**span, "attributes": _attributes(span["attributes"])})
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [span for span in self.spans if span["attributes"].get("hyperloom.kind") == kind]


def _value(value: dict[str, Any]) -> Any:
    if "arrayValue" in value:
        return [_value(item) for item in value["arrayValue"].get("values", [])]
    if "intValue" in value:
        return int(value["intValue"])
    return next(iter(value.values()))


def _attributes(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    return {pair["key"]: _value(pair["value"]) for pair in pairs}


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Collector]:
    received = _Collector()
    monkeypatch.setenv(ENV_OTLP_ENDPOINT, received.url)
    monkeypatch.delenv(ENV_OTLP_RESOURCE_ATTRIBUTES, raising=False)
    monkeypatch.delenv(otlp_trace.ENV_OTLP_TRACE_ID, raising=False)
    try:
        yield received
    finally:
        otlp_trace.flush(10.0)
        received.server.shutdown()


@pytest.fixture
def no_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_OTLP_ENDPOINT, raising=False)


@dataclass(frozen=True)
class _Candidate:
    """A final candidate, as FINAL names one."""

    label: str
    branch: str
    commit: str
    recorded_value: float | None
    root: bool = False


@dataclass(frozen=True)
class _Choice:
    """FINAL's choice, as the session's outcome carries it."""

    chosen: _Candidate | None
    checks: tuple[object, ...]
    reason: str
    metric: str
    primary_conc: int


def _entry(kind: str, at: float, detail: dict[str, Any], branch: str = "") -> SimpleNamespace:
    return SimpleNamespace(kind=kind, at=at, branch=branch, detail=detail)


def _request(request_id: str, purpose: str = "explore", branch: str = "b01") -> dict[str, Any]:
    return {
        "request_id": request_id,
        "kind": "fixed",
        "purpose": purpose,
        "branch_id": branch,
        "parent_commit": "c0",
        "delta": {"config": {"args_add": ["--fast"]}},
    }


def _result(request_id: str, *, validity: str = "succeeded", start: float = 110.0) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "validity": validity,
        "failure_reason": "the node went away" if validity != "succeeded" else None,
        "started_at": start,
        "finished_at": start + 60.0,
        "gpu_seconds": 480.0,
        "sandbox": {"backend": "hosted", "node_name": "n1", "card_occupancy": "free"},
        "phases": [{"name": "boot", "started_at": start, "seconds": 20.0}],
        "rounds": [
            {"phase": "warmup", "concurrency": 16, "metrics": {"total_token_throughput": 900.0}},
            {
                "phase": "measure",
                "concurrency": 16,
                "metrics": {"total_token_throughput": 1000.0, "tpot_p90_ms": 25.0},
                "completed_requests": 64,
                "failed_requests": 0,
            },
        ],
    }


# --- off ------------------------------------------------------------------------------------------------------------


async def test_without_an_endpoint_nothing_is_opened_added_or_wrapped(no_endpoint: None) -> None:
    before = dict(os.environ)
    assert otlp_session.open_session("s1", WORKLOAD) is None
    otlp_session.close_session(None)
    otlp_session.on_decision("phase", "prelude", "", {}, 1.0)
    otlp_session.on_entry(_entry("request", 1.0, _request("r1")))
    run = otlp_session.agent_run("b01", "launch-1")
    run.end("exited", 0)

    async def complete(system: str, user: str) -> str:
        return system + user

    assert run.env == {}
    assert await otlp_session.traced_completion(complete, operation="judge", model="m")("a", "b") == "ab"
    assert dict(os.environ) == before


# --- one run, piece by piece ------------------------------------------------------------------------------------------


def _open(collector: _Collector, **options: Any) -> otlp_session.SessionTrace:
    clock = iter(range(100, 100_000, 10))
    trace = otlp_session.open_session("s1", WORKLOAD, clock=lambda: float(next(clock)), **options)
    assert trace is not None
    return trace


def test_a_test_is_sent_with_its_rounds_phases_and_judgement_under_its_branch(collector: _Collector) -> None:
    trace = _open(collector)
    otlp_session.on_decision("phase", "explore", "", {"explore_end": 9.0}, 100.0)
    otlp_session.on_entry(_entry("lineage", 101.0, {"kind": "open", "branch": "b01", "driver": "specialist"}))
    otlp_session.on_entry(_entry("request", 105.0, _request("r1")))
    otlp_session.on_entry(_entry("result", 171.0, _result("r1")))
    judgement = {"verdict": "improved", "gain_pct": 4.5, "threshold_pct": 2.0, "accuracy": "passed"}
    otlp_session.on_entry(
        _entry("judgement", 172.0, {"request_id": "r1", "judgement": judgement, "conclusion": "committed"}, "b01")
    )
    otlp_session.on_entry(_entry("lineage", 180.0, {"kind": "stop", "branch": "b01", "reason": "judge stopped it"}))
    otlp_session.close_session(
        trace, SimpleNamespace(stop_reason=SessionStopReason.TIME_EXHAUSTED, final=None, error="")
    )

    [branch] = collector.of("branch")
    [test] = collector.of("test")
    [explore] = collector.of("stage")
    assert branch["parentSpanId"] == explore["spanId"] and test["parentSpanId"] == branch["spanId"]
    assert branch["attributes"]["hyperloom.branch.stop_reason"] == "judge stopped it"
    facts = test["attributes"]
    assert (facts["hyperloom.test.purpose"], facts["hyperloom.test.validity"]) == ("explore", "succeeded")
    assert (facts["hyperloom.test.queued_seconds"], facts["hyperloom.test.sandbox.backend"]) == (5.0, "hosted")
    assert json.loads(facts["hyperloom.test.delta_json"]) == {"config": {"args_add": ["--fast"]}}
    assert "status" not in test or test["status"].get("code") != otlp_trace.STATUS_ERROR
    warmup, measured = sorted(
        collector.of("measurement"), key=lambda span: span["attributes"]["hyperloom.measure.round"]
    )
    assert {warmup["parentSpanId"], measured["parentSpanId"]} == {test["spanId"]}
    assert (
        warmup["attributes"]["hyperloom.measure.complete"],
        measured["attributes"]["hyperloom.measure.complete"],
    ) == (
        False,
        True,
    )
    assert measured["attributes"]["hyperloom.measure.total_token_throughput"] == 1000.0
    assert measured["attributes"]["hyperloom.measure.tpot_p90_ms"] == 25.0
    assert (measured["attributes"]["hyperloom.measure.conc"], measured["attributes"]["hyperloom.measure.tp"]) == (
        16,
        WORKLOAD.tp,
    )
    [phase] = collector.of("test_phase")
    assert phase["parentSpanId"] == test["spanId"] and phase["attributes"]["hyperloom.test_phase.name"] == "boot"
    [booked] = collector.of("judgement")
    assert booked["parentSpanId"] == test["spanId"]
    assert booked["attributes"]["hyperloom.judgement.conclusion"] == "committed"
    assert booked["attributes"]["hyperloom.judgement.gain_pct"] == 4.5


def test_a_test_that_measured_nothing_is_an_error_and_a_candidate_that_failed_is_not(collector: _Collector) -> None:
    trace = _open(collector)
    for request_id, validity in (("r1", "measurement_failed"), ("r2", "candidate_failed")):
        otlp_session.on_entry(_entry("request", 105.0, _request(request_id)))
        otlp_session.on_entry(_entry("result", 171.0, _result(request_id, validity=validity)))
    otlp_session.close_session(trace)

    failed = {span["attributes"]["hyperloom.test.request_id"]: span["status"]["code"] for span in collector.of("test")}
    assert failed == {"r1": otlp_trace.STATUS_ERROR, "r2": otlp_trace.STATUS_UNSET}


def test_a_withdrawn_test_an_unknown_one_and_an_unfinished_one_each_say_so(collector: _Collector) -> None:
    trace = _open(collector)
    otlp_session.on_entry(_entry("request", 105.0, _request("r1")))
    otlp_session.on_entry(_entry("withdrawal", 120.0, {"request_id": "r1", "reason": "its branch was stopped"}))
    otlp_session.on_entry(_entry("result", 171.0, _result("r0"), "b09"))  # asked for by an earlier run of the session
    otlp_session.on_entry(_entry("request", 180.0, _request("r2")))
    otlp_session.close_session(trace)

    tests = {span["attributes"]["hyperloom.test.request_id"]: span["attributes"] for span in collector.of("test")}
    assert tests["r1"]["hyperloom.test.status"] == "withdrawn"
    assert tests["r1"]["hyperloom.test.withdrawal_reason"] == "its branch was stopped"
    assert (tests["r0"]["hyperloom.test.request_known"], tests["r0"]["hyperloom.branch"]) == (False, "b09")
    assert tests["r2"]["hyperloom.test.status"] == "unfinished"


def test_the_root_carries_the_task_the_ending_and_what_the_session_hands_on(
    collector: _Collector, tmp_path: Path
) -> None:
    manifest, report = tmp_path / "manifest.json", tmp_path / "report.md"
    version = {"package": "1.2.3", "git_sha": "abc123"}
    manifest.write_text(json.dumps({"started_at": 40.0, "code_version": version}), encoding="utf-8")
    report.write_text("# the session's report", encoding="utf-8")
    trace = _open(collector, manifest=manifest, report=report)
    otlp_session.on_decision("phase", "prelude", "", {}, 100.0)
    otlp_session.on_decision("phase", "close", "", {"stop_reason": "time_exhausted"}, 200.0)
    chosen = _Candidate("integration", "integration", "c9", 1100.0)
    final = _Choice(chosen, (), "it reproduced", "output_throughput", 16)
    ending = SimpleNamespace(stop_reason=SessionStopReason.TIME_EXHAUSTED, final=final, error="")
    otlp_session.close_session(trace, ending)

    [root] = collector.of("session")
    facts = root["attributes"]
    assert "parentSpanId" not in root and int(root["startTimeUnixNano"]) == 40 * 10**9
    assert (facts["hyperloom.model"], facts["hyperloom.framework"], facts["hyperloom.tp"]) == (
        WORKLOAD.model,
        WORKLOAD.framework,
        WORKLOAD.tp,
    )
    assert (facts["hyperloom.stop_reason"], facts["hyperloom.commit"]) == ("time_exhausted", "abc123")
    assert facts["hyperloom.stages"] == ["prelude", "close"]
    assert facts["hyperloom.final.chosen_commit"] == "c9"
    assert json.loads(facts["hyperloom.deliverable_json"])["chosen"]["commit"] == "c9"
    assert facts["hyperloom.final_report"] == "# the session's report"
    assert [span["parentSpanId"] for span in collector.of("stage")] == [root["spanId"]] * 2


def test_the_sweep_of_a_closed_session_adds_a_phase_to_its_trace_and_no_root(collector: _Collector) -> None:
    first = _open(collector)
    otlp_session.close_session(
        first, SimpleNamespace(stop_reason=SessionStopReason.TIME_EXHAUSTED, final=None, error="")
    )
    sweep = _open(collector, root=False, first_stage=otlp_session.STAGE_SWEEP)
    otlp_session.on_entry(_entry("request", 105.0, _request("r1", "final", "integration")))
    otlp_session.on_entry(_entry("result", 171.0, _result("r1")))
    otlp_session.close_session(sweep)

    [root] = collector.of("session")
    [stage] = collector.of("stage")
    [test] = collector.of("test")
    assert {span["traceId"] for span in collector.spans} == {root["traceId"]}
    assert stage["name"] == "sweep" and stage["parentSpanId"] == root["spanId"]
    assert test["parentSpanId"] == stage["spanId"]


def test_the_environment_names_the_session_while_it_is_sent_and_is_put_back_after(collector: _Collector) -> None:
    trace = _open(collector)
    named = os.environ[ENV_OTLP_RESOURCE_ATTRIBUTES]
    assert "hyperloom.session_id=s1" in named and f"hyperloom.framework={WORKLOAD.framework}" in named
    assert os.environ[otlp_trace.ENV_OTLP_TRACE_ID] == trace.trace_id
    otlp_session.on_decision("judge", "applied", "", {"open": 2}, 100.0)
    otlp_session.close_session(trace)

    assert ENV_OTLP_RESOURCE_ATTRIBUTES not in os.environ and otlp_trace.ENV_OTLP_TRACE_ID not in os.environ
    assert all(resource["hyperloom.session_id"] == "s1" for resource in collector.resources)
    assert collector.resources and collector.resources[0]["hyperloom.model"] == WORKLOAD.model


async def test_a_scheduler_model_call_is_a_span_with_what_it_used_and_a_failed_one_an_error(
    collector: _Collector,
) -> None:
    trace = _open(collector)
    seen: list[str | None] = []

    async def complete(system: str, user: str) -> Any:
        seen.append(current_traceparent())
        if user == "fail":
            raise RuntimeError("the gateway timed out")
        tokens = SimpleNamespace(input=1200, output=300, cache_read=1000, cache_write=0)
        return SimpleNamespace(text="{}", tokens=tokens, cost_usd=0.042, stop_reason="end_turn")

    traced = otlp_session.traced_completion(complete, operation="judge", model="claude-test")
    await traced("system", "user")
    with pytest.raises(RuntimeError):
        await traced("system", "fail")
    otlp_session.close_session(trace)

    answered, failed = sorted(collector.of("llm_call"), key=lambda span: int(span["startTimeUnixNano"]))
    facts = answered["attributes"]
    assert (facts["hyperloom.llm.operation"], facts["hyperloom.llm.model"]) == ("judge", "claude-test")
    assert (facts["hyperloom.llm.input_tokens"], facts["hyperloom.llm.cost_usd"]) == (1200, 0.042)
    assert failed["status"]["code"] == otlp_trace.STATUS_ERROR and "timed out" in failed["status"]["message"]
    # A Claude Code process the call starts is filed under the call's own span.
    assert seen == [f"00-{trace.trace_id}-{answered['spanId']}-01", f"00-{trace.trace_id}-{failed['spanId']}-01"]


async def test_the_completions_the_scheduling_side_builds_are_the_traced_ones(
    collector: _Collector, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scripted(call: SingleCall, **options: object) -> Any:
        async def complete(system: str, user: str) -> Any:
            return SimpleNamespace(
                text="{}", tokens=SimpleNamespace(input=7, output=3), cost_usd=None, stop_reason=None
            )

        return complete

    monkeypatch.setitem(llm._BY_PROTOCOL, MESSAGES, scripted)
    complete = llm.completion(SingleCall("claude-test"), component="hyperloom-multibranch", operation="patch_resolver")
    trace = _open(collector)
    await complete("system", "user")
    otlp_session.close_session(trace)

    [call] = collector.of("llm_call")
    facts = call["attributes"]
    assert (facts["hyperloom.llm.operation"], facts["hyperloom.llm.model"]) == ("patch_resolver", "claude-test")
    assert (facts["hyperloom.llm.input_tokens"], facts["hyperloom.llm.output_tokens"]) == (7, 3)
    assert "hyperloom.llm.cost_usd" not in facts  # a model the price sheet does not list


def test_a_launch_of_a_specialist_s_cli_exports_its_telemetry_under_the_launch_s_span(collector: _Collector) -> None:
    trace = _open(collector)
    otlp_session.on_entry(_entry("lineage", 101.0, {"kind": "open", "branch": "b01"}))
    run = otlp_session.agent_run("b01", "conversation-1", resumed=True)
    lost = otlp_session.agent_run("b01", "conversation-2")
    run.end("exited", 0)
    lost.end("lost", None)
    otlp_session.agent_run("b01", "conversation-3")  # still running when the run of the session ends
    otlp_session.close_session(trace)

    [branch] = collector.of("branch")
    runs = {span["attributes"]["hyperloom.agent_run.launch"]: span for span in collector.of("agent_run")}
    assert {span["parentSpanId"] for span in runs.values()} == {branch["spanId"]}
    assert run.env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1" and run.env["OTEL_EXPORTER_OTLP_ENDPOINT"] == collector.url
    assert run.env["TRACEPARENT"] == f"00-{trace.trace_id}-{runs['conversation-1']['spanId']}-01"
    assert "hyperloom.session_id=s1" in run.env["OTEL_RESOURCE_ATTRIBUTES"]
    assert "hyperloom.task_id=b01" in run.env["OTEL_RESOURCE_ATTRIBUTES"]
    assert runs["conversation-1"]["attributes"]["hyperloom.agent_run.resumed"] is True
    assert runs["conversation-1"]["status"]["code"] == otlp_trace.STATUS_UNSET
    assert runs["conversation-2"]["status"]["code"] == otlp_trace.STATUS_ERROR
    assert runs["conversation-3"]["attributes"]["hyperloom.agent_run.state"] == "unfinished"


def test_a_failure_while_sending_never_reaches_the_session(
    collector: _Collector, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = _open(collector)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the emitter broke")

    monkeypatch.setattr(otlp_trace, "emit_span", broken)
    otlp_session.on_decision("judge", "applied", "", {}, 100.0)
    otlp_session.on_entry(_entry("baseline", 100.0, {"root_commit": "c0", "values": {"output_throughput": 1.0}}))
    otlp_session.agent_run("b01").end("exited", 0)
    otlp_session.close_session(trace)


# --- a whole session --------------------------------------------------------------------------------------------------


async def test_the_skeleton_s_session_arrives_as_one_trace_with_no_span_left_without_its_parent(
    collector: _Collector, tmp_path: Path
) -> None:
    stage = _stage(tmp_path)
    stage.judge.tokens, stage.judge.cost_usd = JUDGE_TOKENS, JUDGE_USD
    _script(stage)

    outcome = await stage.run()
    otlp_trace.flush(10.0)

    assert outcome.stop_reason is SessionStopReason.TIME_EXHAUSTED
    spans = collector.spans
    assert len({span["traceId"] for span in spans}) == 1
    assert len({span["spanId"] for span in spans}) == len(spans)
    sent = {span["spanId"] for span in spans}
    assert [span["name"] for span in spans if span.get("parentSpanId") not in sent] == [
        f"hyperloom session · {stage.layout.session_id}"
    ]

    [root] = collector.of("session")
    assert root["attributes"]["hyperloom.stop_reason"] == "time_exhausted"
    assert root["attributes"]["hyperloom.flow"] == "multibranch"
    assert root["attributes"]["hyperloom.final.chosen_commit"]
    assert "MB-report" in root["attributes"]["hyperloom.final_report"] or root["attributes"]["hyperloom.final_report"]
    stages = sorted(collector.of("stage"), key=lambda span: int(span["startTimeUnixNano"]))
    assert [span["name"] for span in stages] == ["prelude", "explore", "final", "close"]
    assert root["attributes"]["hyperloom.stages"] == ["prelude", "explore", "final", "close"]

    branches = {span["attributes"]["hyperloom.branch"]: span for span in collector.of("branch")}
    assert set(branches) == {"b01", "b02", "b03", "b04"}
    tests = collector.of("test")
    purposes = Counter(span["attributes"]["hyperloom.test.purpose"] for span in tests)
    assert purposes["baseline"] >= 1 and purposes["explore"] >= 2 and purposes["final"] >= 1
    explored = [span for span in tests if span["attributes"]["hyperloom.test.purpose"] == "explore"]
    assert all(span["parentSpanId"] == branches[span["attributes"]["hyperloom.branch"]]["spanId"] for span in explored)
    by_id = {span["spanId"]: span for span in spans}
    measured = collector.of("measurement")
    assert measured and all(by_id[span["parentSpanId"]]["attributes"]["hyperloom.kind"] == "test" for span in measured)
    judged = collector.of("judgement")
    assert judged and all(by_id[span["parentSpanId"]]["attributes"]["hyperloom.kind"] == "test" for span in judged)
    assert "committed" in {span["attributes"]["hyperloom.judgement.conclusion"] for span in judged}
    decided = Counter(span["attributes"]["hyperloom.decision.kind"] for span in collector.of("decision"))
    assert decided["judge"] >= 1 and decided["open"] >= 2 and decided["stop"] >= 1 and decided["final"] == 1
    assert collector.of("baseline") and collector.of("merge_attempt")
    spent = [span["attributes"] for span in collector.of("llm_usage")]
    assert JUDGE_USD in {
        facts.get("hyperloom.usage.cost_usd") for facts in spent if facts["hyperloom.usage.source"] == "judge"
    }
