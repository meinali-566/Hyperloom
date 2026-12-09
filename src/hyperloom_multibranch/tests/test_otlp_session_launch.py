# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A specialist's CLI launch while the session is sent as an OTLP trace: the launch's environment switches the CLI's
own telemetry on under the launch's span, and the span ends with the CLI; without an endpoint the environment is
what it was."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from hyperloom_common import otlp_trace
from hyperloom_common.llm.claude_telemetry import ENV_OTLP_ENDPOINT, ENV_OTLP_RESOURCE_ATTRIBUTES
from hyperloom_multibranch import otlp_session

# The specialist session's rig; pytest finds the fixture by its name in this module.
from hyperloom_multibranch.tests.test_specialist_agent_session import (  # noqa: F401 - the fixture is used by name
    BRANCH,
    EXITED_WELL,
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


async def test_without_an_endpoint_a_launch_s_environment_names_no_telemetry(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_OTLP_ENDPOINT, raising=False)

    spec = await _one_launch(rig)

    assert not [name for name in _TELEMETRY if name in spec.env]
