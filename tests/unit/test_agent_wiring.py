# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic tests verifying OrderGuard multi-agent, routing, plugin, and HITL wiring."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool

from app.agent import app, refund_resolution_specialist, root_agent
from app.compaction import OrderGuardEventSummarizer
from app.config import get_model_route_table
from app.memory import schedule_async_memory_consolidation
from app.plugins import ObservabilityPlugin, PolicyGuardrailPlugin
from app.tools import issue_customer_refund_tool


def test_multi_agent_and_strategic_model_routing() -> None:
    assert app.name == "app"
    assert root_agent.name == "orderguard_coordinator"
    assert [sub.name for sub in root_agent.sub_agents] == [
        "refund_resolution_specialist"
    ]

    route_table = get_model_route_table()
    assert isinstance(root_agent.model, Gemini)
    assert isinstance(refund_resolution_specialist.model, Gemini)
    assert root_agent.model.model == route_table["flash"].model_id
    assert refund_resolution_specialist.model.model == route_table["pro"].model_id
    assert root_agent.model.model != refund_resolution_specialist.model.model


def test_app_plugins_compaction_cache_and_resumability_wired() -> None:
    plugin_types = {type(p) for p in app.plugins}
    assert PolicyGuardrailPlugin in plugin_types
    assert ObservabilityPlugin in plugin_types

    assert app.events_compaction_config is not None
    assert isinstance(app.events_compaction_config.summarizer, OrderGuardEventSummarizer)
    assert app.events_compaction_config.token_threshold is not None
    assert app.events_compaction_config.token_threshold > 0

    assert app.context_cache_config is not None
    assert app.context_cache_config.min_tokens > 0

    assert app.resumability_config is not None
    assert app.resumability_config.is_resumable is True


@pytest.mark.asyncio
async def test_memory_and_hitl_hooks_wired() -> None:
    assert any(isinstance(t, PreloadMemoryTool) for t in root_agent.tools)
    assert root_agent.after_agent_callback is schedule_async_memory_consolidation
    assert issue_customer_refund_tool in refund_resolution_specialist.tools

    fake_ctx = SimpleNamespace(state={})
    low_needs_hitl = await issue_customer_refund_tool.check_require_confirmation(
        args={
            "order_id": "ORD-1002",
            "amount_usd": 34.50,
            "reason": "damaged_item",
            "justification": "Cracked mug.",
        },
        tool_context=fake_ctx,
    )
    high_needs_hitl = await issue_customer_refund_tool.check_require_confirmation(
        args={
            "order_id": "ORD-1003",
            "amount_usd": 249.99,
            "reason": "defective_hardware",
            "justification": "Headphones stopped working.",
        },
        tool_context=fake_ctx,
    )
    assert low_needs_hitl is False
    assert high_needs_hitl is True


def test_zero_hardcoded_secrets_in_source() -> None:
    app_dir = Path(__file__).resolve().parents[2] / "app"
    pem_marker = "-----BEGIN " + "PRIVATE KEY-----"
    secret_re = re.compile(
        rf"(AIza[0-9A-Za-z_-]{{30,}}|sk-[A-Za-z0-9]{{20,}}|{re.escape(pem_marker)})"
    )
    for py_file in app_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert not secret_re.search(content), f"Potential hardcoded secret in {py_file}"
