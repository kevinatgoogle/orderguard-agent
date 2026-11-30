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

"""Deterministic unit tests for PII redaction, JSON structured logging, and ObservabilityPlugin."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.observability import get_logger, get_tracer, init_local_tracing
from app.pii import PIIScrubber
from app.plugins.observability import ObservabilityPlugin


@dataclass
class _FakeTool:
    name: str


def test_pii_scrubber_regex_and_recursive_payload() -> None:
    scrubber = PIIScrubber(use_cloud_dlp=False)
    raw = (
        "Contact jane.doe@example.com or (415) 555-0199, SSN 123-45-6789, "
        "card 4111-1111-1111-1111, token sk-abc12345678901234567."
    )
    report = scrubber.scrub_with_report(raw)

    assert report.had_pii is True
    assert "EMAIL_ADDRESS" in report.detected_types
    assert "PHONE_NUMBER" in report.detected_types
    assert "US_SOCIAL_SECURITY_NUMBER" in report.detected_types
    assert "CREDIT_CARD_NUMBER" in report.detected_types
    assert "API_KEY" in report.detected_types
    assert "jane.doe@example.com" not in report.redacted_text
    assert "123-45-6789" not in report.redacted_text
    assert "4111-1111-1111-1111" not in report.redacted_text
    assert "sk-abc12345678901234567" not in report.redacted_text

    nested = scrubber.scrub_payload(
        {"customer": {"email": "bob@example.org", "notes": ["call 555-867-5309"]}}
    )
    assert nested["customer"]["email"] == "[REDACTED_EMAIL]"
    assert nested["customer"]["notes"][0] == "call [REDACTED_PHONE]"


def test_pii_scrubber_cloud_dlp_client_and_fallback() -> None:
    class _FakeDlpClient:
        def deidentify_content(self, request: dict[str, Any]) -> Any:
            val = request["item"]["value"].replace("123 Main St", "[STREET_ADDRESS]")
            return SimpleNamespace(item=SimpleNamespace(value=val))

    scrubber = PIIScrubber(
        use_cloud_dlp=True,
        project_id="synthetic-test-project",
        dlp_client=_FakeDlpClient(),
    )
    result = scrubber.scrub_with_report("Ship to 123 Main St for a@b.com")
    assert "[STREET_ADDRESS]" in result.redacted_text
    assert "[REDACTED_EMAIL]" in result.redacted_text
    assert "CLOUD_DLP" in result.detected_types

    class _FailingDlpClient:
        def deidentify_content(self, request: dict[str, Any]) -> Any:
            raise RuntimeError("DLP offline")

    fallback = PIIScrubber(
        use_cloud_dlp=True,
        project_id="synthetic-test-project",
        dlp_client=_FailingDlpClient(),
    )
    assert fallback.scrub_text("Email test@example.com") == "Email [REDACTED_EMAIL]"


def test_structured_json_logging_includes_trace_and_scrubs_pii(
    capsys: pytest.CaptureFixture[str],
) -> None:
    init_local_tracing()
    logger = get_logger("orderguard.test")
    tracer = get_tracer("orderguard.test")

    with tracer.start_as_current_span("test_parent_span"):
        logger.info(
            "customer_inquiry",
            order_id="ORD-1001",
            customer_note="Reach me at secret.user@example.com",
        )

    captured = capsys.readouterr().out.strip().splitlines()
    assert captured, "Expected structured JSON log output on stdout"
    payload = json.loads(captured[-1])
    assert payload["event"] == "customer_inquiry"
    assert payload["component"] == "orderguard.test"
    assert payload["order_id"] == "ORD-1001"
    assert "secret.user@example.com" not in payload["customer_note"]
    assert "[REDACTED_EMAIL]" in payload["customer_note"]
    assert "trace_id" in payload and len(payload["trace_id"]) == 32
    assert "span_id" in payload and len(payload["span_id"]) == 16


@pytest.mark.asyncio
async def test_observability_plugin_captures_intent_and_outcome(
    capsys: pytest.CaptureFixture[str],
) -> None:
    plugin = ObservabilityPlugin()
    tool = _FakeTool(name="lookup_order_details")
    tool_ctx = SimpleNamespace(invocation_id="inv-42", agent_name="orderguard_coordinator")
    cb_ctx = SimpleNamespace(invocation_id="inv-42", agent_name="orderguard_coordinator")

    await plugin.before_model_callback(
        callback_context=cb_ctx,
        llm_request=LlmRequest(model="gemini-3.8-flash", contents=[]),
    )
    await plugin.after_model_callback(
        callback_context=cb_ctx,
        llm_response=LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_function_call(
                        name="lookup_order_details", args={"order_id": "ORD-1001"}
                    )
                ],
            )
        ),
    )

    await plugin.before_tool_callback(
        tool=tool,
        tool_args={"order_id": "ORD-1001", "note": "email user@example.com"},
        tool_context=tool_ctx,
    )
    await plugin.after_tool_callback(
        tool=tool,
        tool_args={"order_id": "ORD-1001"},
        tool_context=tool_ctx,
        result={"status": "success", "order_id": "ORD-1001"},
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    event_types = [entry.get("event_type") for entry in lines]
    assert "llm_intent" in event_types
    assert "llm_outcome" in event_types
    assert "tool_intent" in event_types
    assert "tool_outcome" in event_types

    tool_intent = next(e for e in lines if e.get("event_type") == "tool_intent")
    assert "user@example.com" not in json.dumps(tool_intent)
    assert "[REDACTED_EMAIL]" in json.dumps(tool_intent)

    tool_outcome = next(e for e in lines if e.get("event_type") == "tool_outcome")
    assert tool_outcome["outcome_status"] == "success"
    assert isinstance(tool_outcome["latency_ms"], float)
