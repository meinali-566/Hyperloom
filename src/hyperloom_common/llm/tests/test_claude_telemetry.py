# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Claude Code's own OTLP export: off by default, and under the right span when on."""

from __future__ import annotations

import pytest

from hyperloom_common.llm.claude_telemetry import (
    ENV_OTLP_CONTENT,
    ENV_OTLP_ENDPOINT,
    ENV_OTLP_HEADERS,
    ENV_OTLP_PROTOCOL,
    ENV_OTLP_RESOURCE_ATTRIBUTES,
    claude_telemetry_env,
    current_traceparent,
    format_traceparent,
    otlp_headers,
    traceparent_scope,
)
from hyperloom_common.llm.llm_config import claude_sdk_env_options

_ENDPOINT = "http://collector:4318"
_PARENT = format_traceparent("a" * 32, "b" * 16)


def test_nothing_is_added_without_an_endpoint() -> None:
    assert claude_telemetry_env(component="specialist", env={}) == {}
    assert claude_telemetry_env(component="specialist", env={ENV_OTLP_CONTENT: "1", "TRACEPARENT": _PARENT}) == {}


def test_the_endpoint_switches_all_three_signals_on() -> None:
    env = claude_telemetry_env(
        component="specialist", operation="run_agent", task="t-7", env={ENV_OTLP_ENDPOINT: _ENDPOINT}
    )

    assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert env["CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"] == "1"
    assert {env[f"OTEL_{signal}_EXPORTER"] for signal in ("TRACES", "LOGS", "METRICS")} == {"otlp"}
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == _ENDPOINT
    assert env["OTEL_EXPORTER_OTLP_PROTOCOL"] == "http/protobuf"
    assert env["OTEL_RESOURCE_ATTRIBUTES"] == (
        "hyperloom.component=specialist,hyperloom.operation=run_agent,hyperloom.task_id=t-7"
    )
    # No parent is known and none is invented; the session's text stays out unless asked for.
    assert "TRACEPARENT" not in env
    assert "OTEL_LOG_USER_PROMPTS" not in env


def test_the_endpoint_s_headers_are_handed_to_the_child_as_they_were_given() -> None:
    given = "Authorization=Bearer t0ken,X-Scope=eval"
    env = claude_telemetry_env(component="specialist", env={ENV_OTLP_ENDPOINT: _ENDPOINT, ENV_OTLP_HEADERS: given})

    assert env["OTEL_EXPORTER_OTLP_HEADERS"] == given
    assert otlp_headers({ENV_OTLP_HEADERS: given}) == {"Authorization": "Bearer t0ken", "X-Scope": "eval"}
    assert "OTEL_EXPORTER_OTLP_HEADERS" not in claude_telemetry_env(
        component="specialist", env={ENV_OTLP_ENDPOINT: _ENDPOINT}
    )
    assert otlp_headers({}) == {} and otlp_headers({ENV_OTLP_HEADERS: "no-value=,=no-name, "}) == {}


def test_resource_attributes_keep_what_is_set_and_encode_ours() -> None:
    env = claude_telemetry_env(
        component="forge",
        task="a,b=c",
        env={
            ENV_OTLP_ENDPOINT: _ENDPOINT,
            ENV_OTLP_PROTOCOL: "http/json",
            ENV_OTLP_RESOURCE_ATTRIBUTES: "hyperloom.session_id=s1,",
            "OTEL_RESOURCE_ATTRIBUTES": "deployment=lab",
            "CLAW_SESSION_ID": "claw-1",
        },
    )

    assert env["OTEL_EXPORTER_OTLP_PROTOCOL"] == "http/json"
    assert env["OTEL_RESOURCE_ATTRIBUTES"] == (
        "deployment=lab,hyperloom.session_id=s1,"
        "hyperloom.component=forge,hyperloom.task_id=a%2Cb%3Dc,hyperloom.claw_session_id=claw-1"
    )


def test_content_is_opt_in() -> None:
    env = claude_telemetry_env(env={ENV_OTLP_ENDPOINT: _ENDPOINT, ENV_OTLP_CONTENT: "1"})

    assert env["OTEL_LOG_TOOL_CONTENT"] == "1"
    assert env["OTEL_LOG_ASSISTANT_RESPONSES"] == "1"
    assert env["BETA_TRACING_ENDPOINT"] == _ENDPOINT


def test_the_parent_is_the_scope_then_the_process_then_none() -> None:
    inherited = format_traceparent("c" * 32, "d" * 16)
    assert current_traceparent({}) is None
    assert current_traceparent({"TRACEPARENT": inherited}) == inherited
    with traceparent_scope(_PARENT):
        assert current_traceparent({"TRACEPARENT": inherited}) == _PARENT
        env = claude_telemetry_env(env={ENV_OTLP_ENDPOINT: _ENDPOINT, "TRACEPARENT": inherited})
        assert env["TRACEPARENT"] == _PARENT
        assert env["CLAUDE_CODE_PROPAGATE_TRACEPARENT"] == "1"
        assert (
            claude_telemetry_env(traceparent=inherited, env={ENV_OTLP_ENDPOINT: _ENDPOINT})["TRACEPARENT"] == inherited
        )
    assert current_traceparent({}) is None


@pytest.mark.parametrize("gateway", [{}, {"ANTHROPIC_BASE_URL": "https://gateway.example", "ANTHROPIC_API_KEY": "k"}])
def test_sdk_children_get_it_with_and_without_a_gateway(gateway: dict[str, str]) -> None:
    off = claude_sdk_env_options(env=dict(gateway), component="orchestration", operation="orchestrate_turn")
    assert "CLAUDE_CODE_ENABLE_TELEMETRY" not in (off.get("env") or {})
    if not gateway:
        assert off == {}

    with traceparent_scope(_PARENT):
        on = claude_sdk_env_options(
            env={**gateway, ENV_OTLP_ENDPOINT: _ENDPOINT}, component="orchestration", operation="orchestrate_turn"
        )
    assert on["env"]["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert on["env"]["TRACEPARENT"] == _PARENT
    assert "hyperloom.component=orchestration" in on["env"]["OTEL_RESOURCE_ATTRIBUTES"]
    if not gateway:
        # Merged over the inherited environment by the SDK: only the telemetry settings, nothing of the caller's.
        assert ENV_OTLP_ENDPOINT not in on["env"]
        assert "setting_sources" not in on
