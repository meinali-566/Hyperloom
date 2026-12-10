# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A specialist's CLI launch while the session is sent as an OTLP trace: the launch's environment switches the CLI's
own telemetry on under the launch's span, and the span ends with the CLI; without an endpoint the environment is
what it was."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from typing import Any

import pytest

from hyperloom_common import otlp_trace
from hyperloom_common.llm.claude_telemetry import ENV_OTLP_ENDPOINT, ENV_OTLP_RESOURCE_ATTRIBUTES
from hyperloom_multibranch import otlp_session
from hyperloom_multibranch.blackboard.tests.factories import intent, request, result
from hyperloom_multibranch.specialist.runtime import SessionIdle

# The specialist session's rig; pytest finds the fixture by its name in this module.
from hyperloom_multibranch.tests.test_specialist_agent_session import (  # noqa: F401 - the fixture is used by name
    BRANCH,
    EXITED_WELL,
    IDLE_TURNS,
    NO_WAITS,
    _end_turn,
    _until,
    rig,
)

_TELEMETRY = ("CLAUDE_CODE_ENABLE_TELEMETRY", "OTEL_EXPORTER_OTLP_ENDPOINT", "TRACEPARENT", "OTEL_RESOURCE_ATTRIBUTES")


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """The spans the process sends, kept instead of posted, with an endpoint configured."""
    spans: list[dict[str, Any]] = []

    def keep(name: str, **span: Any) -> None:
        spans.append({"name": name, **span})

    monkeypatch.setenv(ENV_OTLP_ENDPOINT, "http://collector.invalid:4318")
    monkeypatch.delenv(ENV_OTLP_RESOURCE_ATTRIBUTES, raising=False)
    monkeypatch.delenv(otlp_trace.ENV_OTLP_TRACE_ID, raising=False)
    monkeypatch.setattr(otlp_trace, "emit_span", keep)
    yield spans


async def _one_launch(rig: Any) -> Any:
    rig.workspace.mkdir(parents=True)
    session = rig.session()
    running = asyncio.create_task(session.run())
    await _until(lambda: len(rig.runner.specs) == 1, "the first launch")
    rig.runner.end(1, EXITED_WELL, 3600.0)
    await _until(lambda: len(rig.runner.specs) == 2, "a fresh session")
    await session.stop()
    await asyncio.wait_for(running, 1)
    return rig.runner.specs[0]


async def test_a_launch_carries_the_cli_s_telemetry_settings_and_its_span_ends_with_the_cli(
    rig: Any, sent: list[dict[str, Any]]
) -> None:
    trace = otlp_session.open_session("s-otlp")
    assert trace is not None
    try:
        spec = await _one_launch(rig)
    finally:
        otlp_session.close_session(trace)

    runs = [span for span in sent if span["attributes"].get("hyperloom.kind") == "agent_run"]
    first = min(runs, key=lambda span: span["start"])
    assert spec.env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert spec.env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector.invalid:4318"
    assert spec.env["TRACEPARENT"] == f"00-{trace.trace_id}-{first['span_id']}-01"
    assert f"hyperloom.task_id={BRANCH}" in spec.env["OTEL_RESOURCE_ATTRIBUTES"]
    assert "hyperloom.session_id=s-otlp" in spec.env["OTEL_RESOURCE_ATTRIBUTES"]
    assert (first["attributes"]["hyperloom.branch"], first["attributes"]["hyperloom.agent_run.state"]) == (
        BRANCH,
        "exited",
    )
    assert first["error"] is None and len(runs) == 2


def _launches(sent: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """(state, error) of every launch's span, in the order they were sent."""
    runs = [span for span in sent if span["attributes"].get("hyperloom.kind") == "agent_run"]
    return [(span["attributes"]["hyperloom.agent_run.state"], span["error"]) for span in runs]


async def test_a_launch_its_branch_s_stop_cut_short_ends_stopped_when_the_stop_does(
    rig: Any, sent: list[dict[str, Any]]
) -> None:
    trace = otlp_session.open_session("s-otlp")
    assert trace is not None
    try:
        rig.workspace.mkdir(parents=True)
        session = rig.session()
        running = asyncio.create_task(session.run())
        await _until(lambda: len(rig.runner.specs) == 1, "the launch")
        # As the runtime stops a branch: it cancels the task that waits on the CLI, then stops the session.
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        ended_with_the_stop = _launches(sent)
        await session.stop()
    finally:
        otlp_session.close_session(trace)

    # Sent when the launch was cut short, as a launch that ended well: not left for the session's close to send as
    # unfinished work, hours later and as an error.
    assert ended_with_the_stop == [("stopped", None)]
    assert _launches(sent) == [("stopped", None)]


async def test_a_launch_whose_model_found_nothing_left_to_test_ends_idle(rig: Any, sent: list[dict[str, Any]]) -> None:
    await rig.toolbox_blackboard.write_request(request("r0", intent(BRANCH, rig.root)))
    await rig.toolbox_blackboard.write_result(result("r0"))
    rig.clock.now = time.time()
    trace = otlp_session.open_session("s-otlp")
    assert trace is not None
    try:
        session = rig.session(nudge_waits_s=NO_WAITS)
        running = asyncio.create_task(session.run())
        await _until(lambda: len(rig.runner.specs) == 1, "the launch")
        for nudged in range(1, IDLE_TURNS):
            _end_turn(rig)
            await _until(lambda n=nudged: len(rig.runner.sent) == n, f"nudge {nudged}")
        _end_turn(rig)
        with pytest.raises(SessionIdle):
            await asyncio.wait_for(running, 1)
        ended_idle = _launches(sent)
    finally:
        otlp_session.close_session(trace)

    assert ended_idle == [("idle", None)] and _launches(sent) == [("idle", None)]


async def test_a_launch_that_could_not_start_ends_failed(rig: Any, sent: list[dict[str, Any]]) -> None:
    class Unstartable(type(rig.runner)):  # type: ignore[misc]
        async def launch(self, spec: Any) -> Any:
            raise OSError("no such CLI")

    trace = otlp_session.open_session("s-otlp")
    assert trace is not None
    try:
        rig.workspace.mkdir(parents=True)
        session = rig.session(runner=Unstartable(rig.clock))
        with pytest.raises(OSError, match="no such CLI"):
            await asyncio.wait_for(session.run(), 1)
    finally:
        otlp_session.close_session(trace)

    assert _launches(sent) == [("failed", "the launch failed before its CLI ended")]


async def test_without_an_endpoint_a_launch_s_environment_names_no_telemetry(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_OTLP_ENDPOINT, raising=False)

    spec = await _one_launch(rig)

    assert not [name for name in _TELEMETRY if name in spec.env]
