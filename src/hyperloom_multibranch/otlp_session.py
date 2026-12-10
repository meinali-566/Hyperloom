# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A multi-branch session as one OTLP trace, sent while it runs (opt-in).

Off unless ``HYPERLOOM_OTLP_ENDPOINT`` is set (:mod:`hyperloom_common.otlp_trace`): every function here then returns
at once and adds nothing. On, the trace reads top down::

    session                                 who ran what, how it ended, what it hands on
      prelude | explore | final | close     one per phase of this run
        decision · <kind>                   what the scheduler decided, and why (a judge round, a stop, a merge ...)
        llm call · <operation>              a model call of the scheduler's own (judge, resolver, critic, author)
        branch · <id>                       a specialist branch, from the leg's first sight of it to its stop
          agent run · <id>                  one launch of the branch's agent CLI; Claude Code's own spans hang here
          test · <purpose> · <request>      a test the branch asked for
        test · <purpose> · <request>        a test of the integration branch or of the session itself
          test phase · <name>               how the test spent its time
          measurement · conc <n>            one benchmark round of the test, with the round's metrics
          judgement · <verdict>             how the rule gate or the integrator booked the test
        baseline | merge attempt | lineage · <kind> | llm usage · <source>     what the blackboard recorded
      sweep                                 the concurrency sweep of the closed session

The module is told what happens at five seams and decides nothing: the session's start and end
(:func:`open_session`, :func:`close_session`), every decision the scheduler or the integrator logs
(:func:`on_decision`), every row a blackboard handle appends (:func:`on_entry`), every model call the scheduling side
makes (:func:`traced_completion`) and every launch of a specialist's CLI (:func:`agent_run`). A test runs in a sandbox,
maybe on another machine, so its span is sent when its result is written, from the times the result states.

One session is one trace, its id derived from the session's id, so a run that takes a session up again (a hosted
restart, ``final-only``, ``conc-sweep``) writes into the same trace. Such a run sends the root again once it closes
the session, and a test an earlier run left unfinished again once it settles it: a reader keeps, of two spans with one
id, the one that ended last.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import quote

from hyperloom_common import otlp_trace
from hyperloom_common.llm.claude_telemetry import (
    ENV_OTLP_RESOURCE_ATTRIBUTES,
    claude_telemetry_env,
    format_traceparent,
    traceparent_scope,
)

log = logging.getLogger(__name__)

#: The branch whose tests are the session's own: they hang from the phase they were asked in, not from a branch span.
INTEGRATION_BRANCH = "integration"
STAGE_SWEEP = "sweep"
#: How a launch of a specialist's CLI ended when the CLI itself did not say (``hyperloom.agent_run.state``): the
#: scheduler stopped its branch; its model kept finding nothing to test; or the launch itself failed.
RUN_STOPPED, RUN_IDLE, RUN_FAILED = "stopped", "idle", "failed"
_RUN_LOST = "lost"
_PHASE = "phase"
#: The lineage events a branch span starts and ends at; every other one is a point on it.
_BRANCH_OPENS = frozenset({"open", "split", "reopen"})
_BRANCH_STOPS = frozenset({"stop"})
_MEASURED_OK = "succeeded"
_MEASUREMENT_FAILED = "measurement_failed"
_JSON_ATTRIBUTE_CHARS = 8000
_TEXT_ATTRIBUTE_CHARS = 600
_REPORT_CHARS = 16000
#: The workload fields that say which task a session is a trial of.
_IDENTITY_FIELDS = ("model", "framework", "gpu_type", "precision", "tp", "ep", "conc")
# Left as they are in a resource attribute's value; the rest is percent-encoded, as the reader decodes it.
_SAFE_VALUE_CHARS = "-._~:/@+"

__all__ = [
    "INTEGRATION_BRANCH",
    "RUN_FAILED",
    "RUN_IDLE",
    "RUN_STOPPED",
    "STAGE_SWEEP",
    "AgentRun",
    "SessionTrace",
    "agent_run",
    "close_session",
    "on_decision",
    "on_entry",
    "open_session",
    "traced_completion",
    "workload_identity",
]

# The trace of the session this process runs now; ``None`` between sessions and whenever telemetry is off.
_ACTIVE: "SessionTrace | None" = None


def _plain(value: Any) -> Any:
    """``value`` as JSON-ready data: dataclasses by field, enums by value, as the blackboard's codec writes them."""
    if hasattr(value, "to_document"):
        return value.to_document()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {item.name: _plain(getattr(value, item.name)) for item in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_plain(item) for item in value]
    return value


def _json(value: Any, limit: int = _JSON_ATTRIBUTE_CHARS) -> str | None:
    """``value`` as JSON short enough for an attribute; ``None`` for nothing to say."""
    if value in (None, "", [], {}, ()):
        return None
    text = json.dumps(_plain(value), default=str, sort_keys=True)
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} chars)"


def _text(value: Any, limit: int = _TEXT_ATTRIBUTE_CHARS) -> str | None:
    text = "" if value is None else str(value)
    if not text:
        return None
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} chars)"


def _number(value: Any) -> float | int | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _numbers(prefix: str, values: Any) -> dict[str, Any]:
    """One attribute per number of ``values``, named ``prefix.<key>``."""
    return {f"{prefix}.{key}": item for key, item in _mapping(values).items() if _number(item) is not None}


@dataclass
class _Stage:
    name: str
    span_id: str
    start: float
    detail: Mapping[str, Any]
    last: float = 0.0
    sent: bool = False


@dataclass
class _Branch:
    branch: str
    span_id: str
    parent_id: str
    start: float
    attributes: dict[str, Any]
    last: float = 0.0


@dataclass
class _Test:
    request: Mapping[str, Any]
    requested_at: float
    parent_id: str
    stage: str
    branch_span: bool = False


@dataclass
class AgentRun:
    """One launch of a specialist's CLI: ``env`` is what to add to the launch's environment, :meth:`end` closes it."""

    env: Mapping[str, str] = field(default_factory=dict)
    _trace: "SessionTrace | None" = None
    _key: str = ""

    def end(self, state: str = "", returncode: int | None = None, timed_out: bool = False) -> None:
        if self._trace is not None:
            _guarded(self._trace.end_agent_run, self._key, state, returncode, timed_out)


@dataclass
class _OpenRun:
    span_id: str
    parent_id: str
    start: float
    attributes: dict[str, Any]


class SessionTrace:
    """One run over one session, as spans. Its methods take the trace's lock: the blackboard's handles, the MCP
    service and the scheduler's loop all call in."""

    def __init__(
        self,
        session_id: str,
        *,
        clock: Callable[[], float] = time.time,
        identity: Mapping[str, Any] | None = None,
        root: bool = True,
        first_stage: str = "",
        manifest: Path | None = None,
        report: Path | None = None,
    ) -> None:
        self.session_id = session_id
        self.trace_id = otlp_trace.trace_id_for(session_id)
        self.root_id = self._span_id("session")
        self.identity = {key: value for key, value in (identity or {}).items() if value not in (None, "")}
        self._clock = clock
        self._emits_root = root
        self._manifest, self._report = manifest, report
        self._lock = threading.RLock()
        self.started = clock()
        # Told apart from an earlier run's over the same session: the spans only this run can name carry it.
        self._leg = f"{int(self.started * 1000):x}-{secrets.token_hex(3)}"
        self._stages: list[_Stage] = []
        self._branches: dict[str, _Branch] = {}
        self._tests: dict[str, _Test] = {}
        self._runs: dict[str, _OpenRun] = {}
        self._sequence = 0
        self._closed = False
        # What open_session changed in the process environment, for close_session to put back.
        self.saved_env: dict[str, str | None] = {}
        if first_stage:
            self._enter_stage(first_stage, self.started, {})

    # ids -------------------------------------------------------------------------------------------------------
    def _span_id(self, key: str) -> str:
        return otlp_trace.span_id_for(f"{self.trace_id}:{key}")

    def _next_id(self, kind: str) -> str:
        self._sequence += 1
        return self._span_id(f"{kind}:{self._leg}:{self._sequence}")

    def _test_id(self, request_id: str) -> str:
        return self._span_id(f"test:{request_id}")

    # sending ---------------------------------------------------------------------------------------------------
    def _send(
        self,
        name: str,
        span_id: str,
        parent_id: str | None,
        start: float,
        end: float,
        attributes: Mapping[str, Any],
        error: str | None = None,
    ) -> None:
        otlp_trace.emit_span(
            name,
            trace_id=self.trace_id,
            span_id=span_id,
            parent_id=parent_id,
            start=start,
            end=max(end, start),
            attributes={"hyperloom.session_id": self.session_id, **attributes},
            error=error,
        )

    def _point(self, name: str, kind: str, parent_id: str, at: float, attributes: Mapping[str, Any]) -> None:
        self._send(name, self._next_id(kind), parent_id, at, at, {"hyperloom.kind": kind, **attributes})

    # stages ----------------------------------------------------------------------------------------------------
    @property
    def _stage(self) -> _Stage | None:
        return self._stages[-1] if self._stages else None

    def _stage_parent(self) -> str:
        stage = self._stage
        return stage.span_id if stage else self.root_id

    def _stage_name(self) -> str:
        stage = self._stage
        return stage.name if stage else ""

    def _enter_stage(self, name: str, at: float, detail: Mapping[str, Any]) -> None:
        self._end_stage(at)
        self._stages.append(_Stage(name, self._span_id(f"stage:{name}:{self._leg}"), at, dict(detail), last=at))

    def _end_stage(self, at: float, **attributes: Any) -> None:
        stage = self._stage
        if stage is None or stage.sent:
            return
        self._send(
            stage.name,
            stage.span_id,
            self.root_id,
            stage.start,
            max(at, stage.last),
            {
                "hyperloom.kind": "stage",
                "hyperloom.stage": stage.name,
                "hyperloom.stage.detail_json": _json(stage.detail),
                **attributes,
            },
        )
        stage.sent = True

    def _touch(self, at: float) -> None:
        stage = self._stage
        if stage is not None and not stage.sent:
            stage.last = max(stage.last, at)

    # the scheduler's and the integrator's decisions ---------------------------------------------------------------
    def decision(self, kind: str, reason: str, branch: str, detail: Mapping[str, Any], at: float) -> None:
        with self._lock:
            if self._closed:
                return
            if kind == _PHASE:
                self._enter_stage(reason, at, detail)
                return
            self._touch(at)
            self._point(
                f"decision · {kind}",
                "decision",
                self._stage_parent(),
                at,
                {
                    "hyperloom.stage": self._stage_name(),
                    "hyperloom.decision.kind": kind,
                    "hyperloom.decision.reason": _text(reason),
                    "hyperloom.branch": branch or None,
                    "hyperloom.decision.detail_json": _json(detail),
                },
            )

    # the blackboard's rows ---------------------------------------------------------------------------------------
    def entry(self, kind: str, at: float, branch: str, detail: Mapping[str, Any]) -> None:
        handler = _ENTRY_HANDLERS.get(kind)
        if handler is None:
            return
        with self._lock:
            if self._closed:
                return
            self._touch(at)
            handler(self, at, branch, detail)

    def _on_request(self, at: float, branch: str, request: Mapping[str, Any]) -> None:
        request_id = str(request.get("request_id") or "")
        if not request_id or request_id in self._tests:
            return
        owner = self._branches.get(str(request.get("branch_id") or branch))
        parent_id = owner.span_id if owner else self._stage_parent()
        self._tests[request_id] = _Test(request, at, parent_id, self._stage_name(), branch_span=owner is not None)

    def _test_attributes(self, request_id: str, test: _Test | None, branch: str) -> dict[str, Any]:
        request = test.request if test else {}
        delta = request.get("delta")
        return {
            "hyperloom.kind": "test",
            "hyperloom.stage": test.stage if test else self._stage_name(),
            "hyperloom.branch": request.get("branch_id") or branch or None,
            "hyperloom.test.request_id": request_id,
            # A request this run did not see written: an earlier run of the session asked for it.
            "hyperloom.test.request_known": test is not None,
            "hyperloom.test.kind": request.get("kind"),
            "hyperloom.test.purpose": request.get("purpose"),
            "hyperloom.test.parent_commit": request.get("parent_commit"),
            "hyperloom.test.retest_of": request.get("retest_of"),
            "hyperloom.test.intent_fingerprint": request.get("intent_fingerprint"),
            "hyperloom.test.priority": request.get("priority"),
            "hyperloom.test.accuracy_requested": request.get("accuracy"),
            "hyperloom.test.concurrency": list(request.get("concurrency") or ()) or None,
            "hyperloom.test.delta_json": _json(delta),
        }

    def _on_result(self, at: float, branch: str, result: Mapping[str, Any]) -> None:
        request_id = str(result.get("request_id") or "")
        test = self._tests.pop(request_id, None)
        attributes = self._test_attributes(request_id, test, branch)
        requested = test.requested_at if test else None
        started = _number(result.get("started_at"))
        finished = _number(result.get("finished_at")) or at
        queued = _number(result.get("queued_at")) or requested
        start = started or queued or finished
        validity = str(result.get("validity") or "")
        sandbox = _mapping(result.get("sandbox"))
        attributes.update(
            {
                "hyperloom.test.status": "measured",
                "hyperloom.test.validity": validity,
                "hyperloom.test.failure_class": result.get("failure_class"),
                "hyperloom.test.failure_reason": _text(result.get("failure_reason")),
                "hyperloom.test.queued_seconds": None if queued is None else round(max(0.0, start - queued), 3),
                "hyperloom.test.gpu_seconds": _number(result.get("gpu_seconds")),
                "hyperloom.test.cold_start_seconds": _number(result.get("cold_start_seconds")),
                "hyperloom.test.attempts": len(result.get("attempts") or ()),
                "hyperloom.test.repro_verdict": result.get("repro_verdict") or None,
                "hyperloom.test.warnings": len(result.get("nonfatal_warnings") or ()),
                "hyperloom.test.accuracy_json": _json(result.get("accuracy")),
                "hyperloom.test.sandbox.backend": sandbox.get("backend") or None,
                "hyperloom.test.sandbox.node": sandbox.get("node_name"),
                "hyperloom.test.sandbox.gpu_model": sandbox.get("gpu_model"),
                "hyperloom.test.sandbox.gpu_count": sandbox.get("gpu_count"),
                "hyperloom.test.sandbox.image_digest": sandbox.get("image_digest"),
                "hyperloom.test.sandbox.card_occupancy": sandbox.get("card_occupancy") or None,
            }
        )
        # A candidate that would not run is a finding of the test; only a test that measured nothing failed.
        error = None
        if validity == _MEASUREMENT_FAILED:
            error = f"{validity}: {result.get('failure_reason') or result.get('failure_class') or ''}"
        test_id = self._test_id(request_id)
        purpose = attributes["hyperloom.test.purpose"] or "test"
        self._send(
            f"test · {purpose} · {request_id}",
            test_id,
            test.parent_id if test else self._stage_parent(),
            start,
            finished,
            attributes,
            error,
        )
        for phase in result.get("phases") or ():
            phase = _mapping(phase)
            phase_start = _number(phase.get("started_at"))
            if phase_start is None:
                continue
            self._send(
                f"test phase · {phase.get('name')}",
                self._next_id("test_phase"),
                test_id,
                phase_start,
                phase_start + (_number(phase.get("seconds")) or 0.0),
                {
                    "hyperloom.kind": "test_phase",
                    "hyperloom.test.request_id": request_id,
                    "hyperloom.test_phase.name": phase.get("name"),
                    "hyperloom.test_phase.gpu_seconds": _number(phase.get("gpu_seconds")),
                    "hyperloom.test_phase.point": phase.get("point"),
                },
            )
        for index, measured in enumerate(result.get("rounds") or ()):
            measured = _mapping(measured)
            conc = measured.get("concurrency")
            self._send(
                f"measurement · conc {conc}" if conc is not None else "measurement",
                self._span_id(f"test:{request_id}:round:{index}"),
                test_id,
                start,
                finished,
                {
                    "hyperloom.kind": "measurement",
                    "hyperloom.stage": attributes["hyperloom.stage"],
                    "hyperloom.branch": attributes["hyperloom.branch"],
                    "hyperloom.test.request_id": request_id,
                    "hyperloom.measure.purpose": attributes["hyperloom.test.purpose"],
                    "hyperloom.measure.test_kind": attributes["hyperloom.test.kind"],
                    "hyperloom.measure.commit": attributes["hyperloom.test.parent_commit"],
                    "hyperloom.measure.round": index,
                    "hyperloom.measure.phase": measured.get("phase"),
                    "hyperloom.measure.complete": validity == _MEASURED_OK and measured.get("phase") == "measure",
                    "hyperloom.measure.conc": conc,
                    "hyperloom.measure.tp": self.identity.get("tp"),
                    "hyperloom.measure.completed_requests": measured.get("completed_requests"),
                    "hyperloom.measure.failed_requests": measured.get("failed_requests"),
                    **_numbers("hyperloom.measure", measured.get("metrics")),
                },
            )

    def _on_withdrawal(self, at: float, branch: str, withdrawal: Mapping[str, Any]) -> None:
        request_id = str(withdrawal.get("request_id") or "")
        test = self._tests.pop(request_id, None)
        attributes = self._test_attributes(request_id, test, branch)
        attributes.update(
            {"hyperloom.test.status": "withdrawn", "hyperloom.test.withdrawal_reason": _text(withdrawal.get("reason"))}
        )
        purpose = attributes["hyperloom.test.purpose"] or "test"
        self._send(
            f"test · {purpose} · {request_id}",
            self._test_id(request_id),
            test.parent_id if test else self._stage_parent(),
            test.requested_at if test else at,
            at,
            attributes,
        )

    def _on_judgement(self, at: float, branch: str, write: Mapping[str, Any]) -> None:
        judgement = _mapping(write.get("judgement"))
        request_id = str(write.get("request_id") or "")
        verdict, conclusion = judgement.get("verdict"), write.get("conclusion")
        self._send(
            f"judgement · {verdict} · {conclusion}",
            self._next_id("judgement"),
            self._test_id(request_id),
            at,
            at,
            {
                "hyperloom.kind": "judgement",
                "hyperloom.stage": self._stage_name(),
                "hyperloom.branch": branch or None,
                "hyperloom.test.request_id": request_id,
                "hyperloom.judgement.verdict": verdict,
                "hyperloom.judgement.conclusion": conclusion,
                "hyperloom.judgement.gain_pct": _number(judgement.get("gain_pct")),
                "hyperloom.judgement.threshold_pct": _number(judgement.get("threshold_pct")),
                "hyperloom.judgement.accuracy": judgement.get("accuracy"),
                "hyperloom.judgement.refused_by": list(judgement.get("refused_by") or ()) or None,
                "hyperloom.judgement.fixes_correctness": judgement.get("fixes_correctness"),
                "hyperloom.judgement.foundation_fix": judgement.get("foundation_fix"),
                "hyperloom.judgement.request_ids": list(judgement.get("request_ids") or ()) or None,
                "hyperloom.judgement.commit_id": write.get("commit_id"),
                "hyperloom.judgement.recipe_digest": write.get("recipe_digest"),
                "hyperloom.judgement.retracts_json": _json(write.get("retracts")),
                **_numbers("hyperloom.judgement.recorded", judgement.get("recorded_value")),
            },
        )

    def _on_merge_attempt(self, at: float, branch: str, attempt: Mapping[str, Any]) -> None:
        skipped = attempt.get("skipped_reason") or None
        self._point(
            "merge attempt",
            "merge_attempt",
            self._stage_parent(),
            at,
            {
                "hyperloom.stage": self._stage_name(),
                "hyperloom.branch": branch or INTEGRATION_BRANCH,
                "hyperloom.merge.source_commits": list(attempt.get("source_commits") or ()) or None,
                "hyperloom.merge.integration_head": attempt.get("integration_head"),
                # Set for a merge that was tested: its outcome is the conclusion of that test's judgement.
                "hyperloom.test.request_id": attempt.get("request_id"),
                "hyperloom.merge.skipped_reason": _text(skipped),
                "hyperloom.merge.skipped_outcome": attempt.get("skipped_outcome") if skipped else None,
                "hyperloom.merge.resolved_patches": len(attempt.get("resolved_patches") or ()),
            },
        )

    def _on_lineage(self, at: float, branch: str, event: Mapping[str, Any]) -> None:
        kind, name = str(event.get("kind") or ""), str(event.get("branch") or branch)
        facts = {
            "hyperloom.branch": name,
            "hyperloom.branch.driver": event.get("driver"),
            "hyperloom.branch.focus": _text(event.get("focus")),
            "hyperloom.branch.from_commit": event.get("from_commit") or None,
            "hyperloom.branch.from_branch": event.get("from_branch") or None,
            "hyperloom.branch.repairs": event.get("repairs") or None,
        }
        spanned = name != INTEGRATION_BRANCH and bool(name)
        if spanned and kind in _BRANCH_OPENS and name not in self._branches:
            self._open_branch(name, at, {**facts, "hyperloom.branch.opened_by": kind})
        owner = self._branches.get(name)
        self._point(
            f"lineage · {kind} · {name}",
            "lineage",
            owner.span_id if owner else self._stage_parent(),
            at,
            {
                **facts,
                "hyperloom.stage": self._stage_name(),
                "hyperloom.lineage.kind": kind,
                "hyperloom.lineage.commit_id": event.get("commit_id") or None,
                "hyperloom.lineage.reason": _text(event.get("reason")),
                "hyperloom.lineage.tests": event.get("tests") or None,
                "hyperloom.lineage.recipe_digest": event.get("recipe_digest"),
            },
        )
        if owner is not None and kind in _BRANCH_STOPS:
            self._close_branch(owner, at, stop_reason=_text(event.get("reason")))

    def _open_branch(self, name: str, at: float, attributes: Mapping[str, Any]) -> _Branch:
        owner = _Branch(
            name,
            self._span_id(f"branch:{name}:{self._leg}"),
            self._stage_parent(),
            at,
            {"hyperloom.kind": "branch", "hyperloom.stage": self._stage_name(), **attributes},
            last=at,
        )
        self._branches[name] = owner
        return owner

    def _close_branch(self, owner: _Branch, at: float, *, stop_reason: str | None, error: str | None = None) -> None:
        self._branches.pop(owner.branch, None)
        self._send(
            f"branch · {owner.branch}",
            owner.span_id,
            owner.parent_id,
            owner.start,
            max(at, owner.last),
            {**owner.attributes, "hyperloom.branch.stop_reason": stop_reason},
            error,
        )

    def _on_baseline(self, at: float, branch: str, record: Mapping[str, Any]) -> None:
        self._point(
            "baseline",
            "baseline",
            self._stage_parent(),
            at,
            {
                "hyperloom.stage": self._stage_name(),
                "hyperloom.baseline.root_commit": record.get("root_commit"),
                "hyperloom.baseline.request_ids": list(record.get("request_ids") or ()) or None,
                "hyperloom.baseline.source": record.get("source") or None,
                "hyperloom.baseline.wall_seconds": _number(record.get("wall_seconds")),
                **_numbers("hyperloom.baseline.value", record.get("values")),
                **_numbers("hyperloom.baseline.dispersion_pct", record.get("dispersion_pct")),
                **_numbers("hyperloom.baseline.threshold_pct", record.get("threshold_pct")),
            },
        )

    def _on_llm_usage(self, at: float, branch: str, usage: Mapping[str, Any]) -> None:
        name = str(usage.get("branch") or branch)
        owner = self._branches.get(name)
        tokens = _mapping(usage.get("tokens"))
        self._point(
            f"llm usage · {usage.get('source')}",
            "llm_usage",
            owner.span_id if owner else self._stage_parent(),
            at,
            {
                "hyperloom.stage": self._stage_name(),
                "hyperloom.branch": name or None,
                "hyperloom.usage.source": usage.get("source"),
                "hyperloom.usage.launch": usage.get("launch") or None,
                # What the session's own price sheet charges; ``None`` for a model the sheet does not list.
                "hyperloom.usage.cost_usd": _number(usage.get("cost_usd")),
                "hyperloom.usage.input_tokens": tokens.get("input"),
                "hyperloom.usage.output_tokens": tokens.get("output"),
                "hyperloom.usage.cache_read_tokens": tokens.get("cache_read"),
                "hyperloom.usage.cache_write_tokens": tokens.get("cache_write"),
            },
        )

    # the scheduling side's own model calls ---------------------------------------------------------------------
    def llm_call(self) -> tuple[str, str, float]:
        """Open a call: its span id, its parent's, and when it started."""
        with self._lock:
            return self._next_id("llm_call"), self._stage_parent(), self._clock()

    def end_llm_call(
        self, opened: tuple[str, str, float], operation: str, model: str, reply: Any, error: str | None
    ) -> None:
        span_id, parent_id, start = opened
        tokens = getattr(reply, "tokens", None)
        with self._lock:
            end = self._clock()
            self._touch(end)
            self._send(
                f"llm call · {operation}",
                span_id,
                parent_id,
                start,
                end,
                {
                    "hyperloom.kind": "llm_call",
                    "hyperloom.stage": self._stage_name(),
                    "hyperloom.llm.operation": operation,
                    "hyperloom.llm.model": model,
                    "hyperloom.llm.stop_reason": getattr(reply, "stop_reason", None),
                    # The same figures the call's ``llm usage`` row carries: named apart so nothing sums them twice.
                    "hyperloom.llm.cost_usd": _number(getattr(reply, "cost_usd", None)),
                    "hyperloom.llm.input_tokens": getattr(tokens, "input", None),
                    "hyperloom.llm.output_tokens": getattr(tokens, "output", None),
                    "hyperloom.llm.cache_read_tokens": getattr(tokens, "cache_read", None),
                    "hyperloom.llm.cache_write_tokens": getattr(tokens, "cache_write", None),
                },
                error,
            )

    # a specialist's CLI ----------------------------------------------------------------------------------------
    def start_agent_run(self, branch: str, launch: str, resumed: bool) -> AgentRun:
        with self._lock:
            owner = self._branches.get(branch)
            span_id = self._next_id("agent_run")
            start = self._clock()
            key = f"{branch}:{span_id}"
            self._runs[key] = _OpenRun(
                span_id,
                owner.span_id if owner else self._stage_parent(),
                start,
                {
                    "hyperloom.kind": "agent_run",
                    "hyperloom.stage": self._stage_name(),
                    "hyperloom.branch": branch,
                    "hyperloom.agent": branch,
                    "hyperloom.agent_run.launch": launch or None,
                    "hyperloom.agent_run.resumed": resumed,
                },
            )
        env = claude_telemetry_env(
            component="specialist",
            operation="branch_session",
            task=branch,
            traceparent=format_traceparent(self.trace_id, span_id),
        )
        return AgentRun(env, self, key)

    def end_agent_run(self, key: str, state: str, returncode: int | None, timed_out: bool) -> None:
        with self._lock:
            opened = self._runs.pop(key, None)
            if opened is None:
                return
            end = self._clock()
            self._touch(end)
            owner = self._branches.get(str(opened.attributes.get("hyperloom.branch")))
            if owner is not None:
                owner.last = max(owner.last, end)
            failed = state in (_RUN_LOST, RUN_FAILED) or bool(returncode and not timed_out)
            error = None
            if failed:
                error = (
                    "the launch failed before its CLI ended"
                    if state == RUN_FAILED
                    else f"the CLI ended {state or 'badly'} (return code {returncode})"
                )
            self._send(
                f"agent run · {opened.attributes['hyperloom.branch']}",
                opened.span_id,
                opened.parent_id,
                opened.start,
                end,
                {
                    **opened.attributes,
                    "hyperloom.agent_run.state": state or None,
                    "hyperloom.agent_run.returncode": returncode,
                    "hyperloom.agent_run.timed_out": timed_out,
                },
                error,
            )

    # the end ---------------------------------------------------------------------------------------------------
    def close(self, ending: Any = None) -> None:
        """Send what is still open, the last phase and, for a run that closes the session, the root. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            end = self._clock()
            unfinished = "not finished when this run of the session ended"
            for key, opened in list(self._runs.items()):
                attributes = {**opened.attributes, "hyperloom.agent_run.state": "unfinished"}
                self._send(
                    f"agent run · {opened.attributes['hyperloom.branch']}",
                    opened.span_id,
                    opened.parent_id,
                    opened.start,
                    end,
                    attributes,
                    unfinished,
                )
            self._runs.clear()
            for request_id, test in list(self._tests.items()):
                attributes = self._test_attributes(request_id, test, "")
                attributes["hyperloom.test.status"] = "unfinished"
                purpose = attributes["hyperloom.test.purpose"] or "test"
                self._send(
                    f"test · {purpose} · {request_id}",
                    self._test_id(request_id),
                    test.parent_id,
                    test.requested_at,
                    end,
                    attributes,
                    unfinished,
                )
            self._tests.clear()
            for owner in list(self._branches.values()):
                self._close_branch(owner, end, stop_reason=None, error=unfinished)
            self._end_stage(end)
            if self._emits_root:
                self._send_root(ending, end)

    def _send_root(self, ending: Any, end: float) -> None:
        manifest = _read_json(self._manifest)
        stop_reason = _plain(getattr(ending, "stop_reason", None))
        final = getattr(ending, "final", None)
        error = getattr(ending, "error", "") or ""
        chosen = _plain(getattr(final, "chosen", None))
        started = _number(manifest.get("started_at")) or self.started
        attributes: dict[str, Any] = {
            "hyperloom.kind": "session",
            "hyperloom.flow": "multibranch",
            **{f"hyperloom.{key}": value for key, value in self.identity.items()},
            "hyperloom.commit": _mapping(manifest.get("code_version")).get("git_sha") or None,
            "hyperloom.package_version": _mapping(manifest.get("code_version")).get("package") or None,
            "hyperloom.status": stop_reason,
            "hyperloom.stop_reason": stop_reason,
            "hyperloom.error": _text(error),
            "hyperloom.stages": [stage.name for stage in self._stages],
            "hyperloom.run_started_at": self.started,
            "hyperloom.final.chosen_commit": _mapping(chosen).get("commit"),
            "hyperloom.final.chosen_branch": _mapping(chosen).get("branch"),
            "hyperloom.final.chosen_is_root": _mapping(chosen).get("root"),
            "hyperloom.final.reason": _text(getattr(final, "reason", None), _JSON_ATTRIBUTE_CHARS),
            "hyperloom.final.metric": getattr(final, "metric", None),
            "hyperloom.final.primary_conc": getattr(final, "primary_conc", None),
            "hyperloom.deliverable_json": _json(
                None
                if final is None
                else {
                    "chosen": chosen,
                    "checks": _plain(getattr(final, "checks", ())),
                    "reason": getattr(final, "reason", ""),
                    "metric": getattr(final, "metric", ""),
                    "primary_conc": getattr(final, "primary_conc", None),
                },
                _REPORT_CHARS,
            ),
            "hyperloom.final_report": _text(_read_text(self._report), _REPORT_CHARS),
        }
        self._send(
            f"hyperloom session · {self.session_id}",
            self.root_id,
            None,
            min(started, self.started),
            end,
            attributes,
            _text(error) if error else None,
        )


_ENTRY_HANDLERS: dict[str, Callable[[SessionTrace, float, str, Mapping[str, Any]], None]] = {
    "request": SessionTrace._on_request,
    "result": SessionTrace._on_result,
    "withdrawal": SessionTrace._on_withdrawal,
    "judgement": SessionTrace._on_judgement,
    "merge_attempt": SessionTrace._on_merge_attempt,
    "lineage": SessionTrace._on_lineage,
    "baseline": SessionTrace._on_baseline,
    "llm_usage": SessionTrace._on_llm_usage,
}


def _read_json(path: Path | None) -> Mapping[str, Any]:
    if path is None:
        return {}
    try:
        return _mapping(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _read_text(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""


def _guarded(work: Callable[..., Any], *args: Any) -> Any:
    """Run ``work``; tracing must never stop the step it describes, so what it raises is logged and dropped."""
    try:
        return work(*args)
    except Exception:
        name = getattr(work, "__name__", work)
        log.warning("otlp: %s failed; the session goes on without that span", name, exc_info=True)
        return None


def _resource_attributes(existing: str, own: Mapping[str, Any]) -> str:
    """``existing`` resource attributes with the session's, less the keys ``existing`` already names."""
    named = {item.partition("=")[0].strip() for item in existing.split(",")}
    added = [
        f"{key}={quote(str(value), safe=_SAFE_VALUE_CHARS)}"
        for key, value in own.items()
        if value not in (None, "") and key not in named
    ]
    return ",".join(part for part in (existing.strip().strip(","), *added) if part)


def workload_identity(workload: Any) -> dict[str, Any]:
    """Which task a session of ``workload`` is a trial of, as attributes of its root span and of its resource."""
    identity = {name: getattr(workload, name, None) for name in _IDENTITY_FIELDS}
    identity["workload"] = _plain(getattr(workload, "kind", None))
    identity["metric"] = getattr(workload, "metric", None)
    identity["claw_session_id"] = (os.environ.get("CLAW_SESSION_ID") or "").strip() or None
    identity["run_id"] = (os.environ.get("HYPERLOOM_RUN_ID") or "").strip() or None
    identity["image"] = (os.environ.get("HYPERLOOM_ACTIVE_IMAGE_REF") or "").strip() or None
    identity["image_digest"] = (os.environ.get("HYPERLOOM_ACTIVE_IMAGE_DIGEST") or "").strip() or None
    return identity


def open_session(
    session_id: str,
    workload: Any = None,
    *,
    clock: Callable[[], float] = time.time,
    root: bool = True,
    first_stage: str = "",
    manifest: Path | None = None,
    report: Path | None = None,
) -> SessionTrace | None:
    """Start sending this run over the session ``session_id``; ``None``, and nothing started, when telemetry is off.

    ``root`` is whether the run closes the session, and so sends its root span when it ends; a run that only adds to a
    closed session (its concurrency sweep) passes ``False`` and names the phase it is as ``first_stage``. ``manifest``
    and ``report`` are the session's files the root span reads its code version, first start and closing report from.
    Pair with :func:`close_session`.
    """
    global _ACTIVE
    if not otlp_trace.enabled():
        return None
    try:
        trace = SessionTrace(
            session_id,
            clock=clock,
            identity=workload_identity(workload) if workload is not None else None,
            root=root,
            first_stage=first_stage,
            manifest=manifest,
            report=report,
        )
    except Exception:
        log.warning("otlp: the session's trace could not be started", exc_info=True)
        return None
    changed = (otlp_trace.ENV_OTLP_TRACE_ID, ENV_OTLP_RESOURCE_ATTRIBUTES)
    trace.saved_env = {name: os.environ.get(name) for name in changed}
    own = {"hyperloom.session_id": session_id, **{f"hyperloom.{key}": value for key, value in trace.identity.items()}}
    os.environ[otlp_trace.ENV_OTLP_TRACE_ID] = trace.trace_id
    os.environ[ENV_OTLP_RESOURCE_ATTRIBUTES] = _resource_attributes(
        trace.saved_env[ENV_OTLP_RESOURCE_ATTRIBUTES] or "", own
    )
    _ACTIVE = trace
    return trace


def close_session(trace: SessionTrace | None, ending: Any = None) -> None:
    """End what :func:`open_session` started: send what is open and, for a run that closes the session, the root span
    with ``ending`` (the session's outcome: its stop reason, final choice and error). Does nothing for ``None``."""
    global _ACTIVE
    if trace is None:
        return
    _guarded(trace.close, ending)
    if not otlp_trace.flush(10.0):
        log.warning("otlp: the session's last spans were still queued after 10 s")
    if _ACTIVE is trace:
        _ACTIVE = None
    for name, value in trace.saved_env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def on_decision(kind: Any, reason: str, branch: str, detail: Mapping[str, Any], at: float) -> None:
    """A decision the scheduler or the integrator logged; a ``phase`` decision opens the session's next phase."""
    trace = _ACTIVE
    if trace is not None:
        _guarded(trace.decision, str(_plain(kind)), reason, branch, _mapping(_plain(detail)), at)


def on_entry(entry: Any) -> None:
    """A row a blackboard handle of this process appended (its ``kind``, ``at``, ``branch`` and encoded ``detail``)."""
    trace = _ACTIVE
    if trace is not None:
        _guarded(trace.entry, str(_plain(entry.kind)), entry.at, entry.branch, _mapping(entry.detail))


def traced_completion(
    complete: Callable[[str, str], Awaitable[Any]], *, operation: str, model: str
) -> Callable[[str, str], Awaitable[Any]]:
    """``complete``, each call of it sent as a span: how long it took, what it used and cost, and how it failed. A
    Claude Code process the call starts is filed under that span."""

    async def traced(system: str, user: str) -> Any:
        trace = _ACTIVE
        opened = _guarded(trace.llm_call) if trace is not None else None
        if trace is None or opened is None:
            return await complete(system, user)
        reply, error = None, None
        try:
            with traceparent_scope(format_traceparent(trace.trace_id, opened[0])):
                reply = await complete(system, user)
            return reply
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _guarded(trace.end_llm_call, opened, operation, model, reply, error)

    return traced


def agent_run(branch: str, launch: str = "", *, resumed: bool = False) -> AgentRun:
    """Open the span of one launch of ``branch``'s agent CLI. The :class:`AgentRun` it returns holds what to add to the
    launch's environment so that the CLI's own telemetry arrives under that span, and is ended with how the CLI
    ended; with telemetry off it holds nothing and ending it does nothing."""
    trace = _ACTIVE
    if trace is None:
        return AgentRun()
    return _guarded(trace.start_agent_run, branch, launch, resumed) or AgentRun()
