"""Regression tests for Cortensor Router setup, health probes, and completion tool turns."""

from __future__ import annotations

import os
from unittest.mock import patch

from openminion.base.config import OpenMinionConfig
from openminion.modules.llm.providers.cortensor.adapter import CortensorProvider
from openminion.modules.llm.schemas import LLMRequest, Message, ToolCall, ToolSpec
from openminion.modules.llm.setup_catalog import get_setup_preset
from openminion.services.health.probes import probe_provider_session


def test_cortensor_router_preset_allows_authless_local_setup() -> None:
    """Bug 1: Local Cortensor Router (127.0.0.1:8080) should not require an API key during --no-chat setup."""
    preset = get_setup_preset("cortensor-router")
    assert preset.default_base_url.startswith("http://127.0.0.1:")
    assert preset.requires_credential is False


def test_probe_provider_session_honors_cortensor_env_overrides() -> None:
    """Bug 2: Health/doctor session probe must honor CORTENSOR_SESSION_ID / CORTENSOR_API_MODE env overrides."""
    config = OpenMinionConfig()
    config.providers.cortensor.session_id = 0
    config.providers.cortensor.session_ids = []
    config.providers.cortensor.base_url = "http://127.0.0.1:8080/api/v2/completions"
    config.providers.cortensor.api_mode = "auto"

    with patch.dict(os.environ, {"CORTENSOR_SESSION_ID": "42"}, clear=False):
        probe = probe_provider_session(config, "cortensor")
        assert probe is not None
        assert probe.status == "ok", f"Expected ok with CORTENSOR_SESSION_ID=42, got {probe}"
        assert "42" in probe.message

    with patch.dict(
        os.environ,
        {"CORTENSOR_SESSION_ID": "", "CORTENSOR_API_MODE": "openai_chat"},
        clear=False,
    ):
        probe_chat = probe_provider_session(config, "cortensor")
        assert probe_chat is None


def test_cortensor_completion_prompt_respects_strategy_and_tool_history() -> None:
    """Bug 3: Completion mode must honor config tool_call_strategy and preserve assistant tool_calls + tool outputs."""
    provider = CortensorProvider()
    tool_spec = ToolSpec(
        name="inspect_router_node",
        description="Inspect router node latency",
        input_schema={"type": "object", "properties": {"node_id": {"type": "string"}}},
    )

    # Part A: config tool_call_strategy='native' (no fallback) must not inject fallback prompt instructions
    req_first = LLMRequest(
        messages=[Message(role="user", content="Check node alpha")],
        tools=[tool_spec],
    )
    payload_native = provider._build_completion_payload(
        request=req_first,
        config={"tool_call_strategy": "native"},
        model="gpt-oss-20b",
        session_id=7,
    )
    assert "tool_calls" not in payload_native["prompt"].lower()

    # Part B: multi-turn follow-up after tool execution must retain assistant tool_calls and user question
    req_followup = LLMRequest(
        messages=[
            Message(role="user", content="Check node alpha"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="inspect_router_node",
                        arguments={"node_id": "alpha"},
                    )
                ],
            ),
            Message(
                role="tool",
                name="inspect_router_node",
                tool_call_id="call_1",
                content='{"node_id": "alpha", "p95_ms": 142, "healthy": true}',
            ),
        ],
        tools=[tool_spec],
    )
    payload_followup = provider._build_completion_payload(
        request=req_followup,
        config={"tool_call_strategy": "hybrid"},
        model="gpt-oss-20b",
        session_id=7,
    )
    prompt_text = payload_followup["prompt"]
    assert "inspect_router_node" in prompt_text
    assert '"node_id": "alpha"' in prompt_text
    assert "user: Check node alpha" in prompt_text
    assert not prompt_text.endswith('user: {"node_id": "alpha", "p95_ms": 142, "healthy": true}\n\nassistant:')
