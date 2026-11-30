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

"""Runner-wide observability plugin capturing structured Intent vs. Outcome logs & OTel spans.

For every LLM turn and tool execution across all sub-agents, this plugin records:
- **Intent** before execution (``llm_intent`` / ``tool_intent``) with PII-scrubbed
  arguments and target metadata.
- **Outcome** after execution (``llm_outcome`` / ``tool_outcome`` / ``tool_error``)
  with execution latency, status, and PII-scrubbed result summaries.
- **Distributed OpenTelemetry spans** linking agent turns to tool calls.
"""

from __future__ import annotations

import time
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from opentelemetry.trace import Span, Status, StatusCode

from app.observability import get_logger, get_tracer
from app.pii import get_pii_scrubber

logger = get_logger("orderguard.telemetry")
tracer = get_tracer("orderguard.plugin")


class ObservabilityPlugin(BasePlugin):
    """ADK BasePlugin emitting Intent vs. Outcome JSON logs and OpenTelemetry spans."""

    def __init__(self) -> None:
        super().__init__(name="orderguard_observability")
        self._tool_starts: dict[str, tuple[float, Span]] = {}
        self._model_starts: dict[str, float] = {}

    @staticmethod
    def _tool_key(tool: BaseTool, tool_context: ToolContext) -> str:
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        return f"{invocation_id}:{tool.name}"

    @staticmethod
    def _model_key(callback_context: CallbackContext) -> str:
        invocation_id = getattr(callback_context, "invocation_id", "unknown")
        agent_name = getattr(callback_context, "agent_name", "unknown")
        return f"{invocation_id}:{agent_name}"

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Record model invocation intent before calling Gemini."""
        key = self._model_key(callback_context)
        self._model_starts[key] = time.perf_counter()

        content_count = len(llm_request.contents) if llm_request.contents else 0
        logger.info(
            "llm_intent",
            event_type="llm_intent",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            invocation_id=getattr(callback_context, "invocation_id", "unknown"),
            model=getattr(llm_request, "model", "unknown"),
            message_count=content_count,
        )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Record actual model outcome, planned tool calls, and latency."""
        key = self._model_key(callback_context)
        start = self._model_starts.pop(key, None)
        latency_ms = round((time.perf_counter() - start) * 1000, 2) if start else None

        planned_tools: list[str] = []
        has_text = False
        if llm_response.content and llm_response.content.parts:
            for part in llm_response.content.parts:
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    planned_tools.append(str(fc.name))
                elif part.text:
                    has_text = True

        usage = getattr(llm_response, "usage_metadata", None)
        logger.info(
            "llm_outcome",
            event_type="llm_outcome",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            invocation_id=getattr(callback_context, "invocation_id", "unknown"),
            latency_ms=latency_ms,
            planned_tools=planned_tools,
            has_text_response=has_text,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Record the agent's intended tool action and open a linked OTel span."""
        scrubber = get_pii_scrubber()
        scrubbed_args = scrubber.scrub_payload(tool_args)
        span = tracer.start_span(f"orderguard.plugin.tool.{tool.name}")
        span.set_attribute("orderguard.tool.name", tool.name)
        span.set_attribute(
            "orderguard.agent.name", getattr(tool_context, "agent_name", "unknown")
        )
        key = self._tool_key(tool, tool_context)
        self._tool_starts[key] = (time.perf_counter(), span)

        logger.info(
            "tool_intent",
            event_type="tool_intent",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            invocation_id=getattr(tool_context, "invocation_id", "unknown"),
            tool_name=tool.name,
            intended_args=scrubbed_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record the actual tool execution outcome, status, and latency."""
        del tool_args
        key = self._tool_key(tool, tool_context)
        entry = self._tool_starts.pop(key, None)
        latency_ms: float | None = None
        if entry is not None:
            start, span = entry
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            outcome_status = (
                result.get("status", "unknown") if isinstance(result, dict) else "ok"
            )
            span.set_attribute("orderguard.tool.outcome_status", str(outcome_status))
            span.set_attribute("orderguard.tool.latency_ms", latency_ms)
            span.set_status(Status(StatusCode.OK))
            span.end()

        scrubbed_result = get_pii_scrubber().scrub_payload(result)
        logger.info(
            "tool_outcome",
            event_type="tool_outcome",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            invocation_id=getattr(tool_context, "invocation_id", "unknown"),
            tool_name=tool.name,
            outcome_status=(
                scrubbed_result.get("status", "unknown")
                if isinstance(scrubbed_result, dict)
                else "ok"
            ),
            latency_ms=latency_ms,
            outcome_summary=scrubbed_result,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Record structured tool errors and mark the OTel span as errored."""
        del tool_args
        key = self._tool_key(tool, tool_context)
        entry = self._tool_starts.pop(key, None)
        latency_ms: float | None = None
        if entry is not None:
            start, span = entry
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            span.end()

        logger.error(
            "tool_error",
            event_type="tool_error",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            invocation_id=getattr(tool_context, "invocation_id", "unknown"),
            tool_name=tool.name,
            latency_ms=latency_ms,
            error_type=type(error).__name__,
            error_message=str(error),
        )
        return None
