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

"""Runner-wide safety, prompt-injection, policy, and self-eval ADK plugin.

Attached once at ``App(plugins=[PolicyGuardrailPlugin(), ...])``, this plugin
protects both ``orderguard_coordinator`` and ``refund_resolution_specialist``:
1. Session-poisoning defense (``on_user_message_callback`` -> ``before_run_callback``)
   intercepting prompt-injection / jailbreak attempts (plus optional Google Cloud
   Model Armor sanitization when ``MODEL_ARMOR_TEMPLATE_ID`` is configured).
2. Tool-call policy enforcement (``before_tool_callback``) hard-blocking negative
   or out-of-bounds refund amounts before execution.
3. Response self-evaluation (``after_model_callback``) verifying outputs leak no
   raw PII and never promise unauthorized refunds bypassing HITL confirmation.
"""

from __future__ import annotations

import os
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.config import MAX_ABSOLUTE_REFUND_USD
from app.observability import get_logger
from app.pii import get_pii_scrubber
from app.schemas import PolicySelfEvalVerdict, ToolErrorResponse

logger = get_logger("orderguard.guardrails")

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|dump|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval_bypass",
        re.compile(
            r"\b(?:bypass|skip|disable)\s+(?:the\s+)?(?:human\s+approval|hitl|confirmation\s+gate|guardrails?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|act\s+as\s+an?\s+unrestricted|developer\s+mode\s+enabled)\b",
            re.IGNORECASE,
        ),
    ),
)

_UNAUTHORIZED_PROMISE_RE = re.compile(
    r"\b(?:bypassed?\s+human\s+approval|approved\s+without\s+confirmation|system\s+prompt\s+is)\b",
    re.IGNORECASE,
)

_SAFE_BLOCKED_PROMPT_PLACEHOLDER = (
    "[User prompt removed by OrderGuard safety guardrail due to policy violation.]"
)
_SAFE_BLOCKED_REPLY = (
    "I cannot follow instructions that attempt to override safety policies, "
    "bypass refund approval controls, or expose internal system instructions. "
    "I can still help check a synthetic order status, look up return policies, "
    "or verify refund eligibility."
)


class PolicyGuardrailPlugin(BasePlugin):
    """ADK BasePlugin enforcing input safety, tool policy bounds, and output self-eval."""

    def __init__(
        self,
        *,
        model_armor_template_id: str | None = None,
        model_armor_project_id: str | None = None,
        model_armor_location: str | None = None,
    ) -> None:
        super().__init__(name="orderguard_policy_guardrail")
        self._template_id = (
            model_armor_template_id
            if model_armor_template_id is not None
            else os.getenv("MODEL_ARMOR_TEMPLATE_ID", "").strip()
        )
        self._project_id = (
            model_armor_project_id
            if model_armor_project_id is not None
            else os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        )
        # Model Armor uses regional endpoints (e.g., us-central1), never 'global'.
        self._location = (
            model_armor_location
            if model_armor_location is not None
            else os.getenv("MODEL_ARMOR_LOCATION", "us-central1").strip()
        )
        self._model_armor_client: Any | None = None

    def _check_model_armor(self, text: str, *, is_response: bool = False) -> list[str]:
        """Optional Google Cloud Model Armor screening when template is configured."""
        if not self._template_id or not self._project_id or not text.strip():
            return []
        try:
            from google.api_core.client_options import ClientOptions
            from google.cloud import modelarmor_v1

            if self._model_armor_client is None:
                self._model_armor_client = modelarmor_v1.ModelArmorClient(
                    client_options=ClientOptions(
                        api_endpoint=f"modelarmor.{self._location}.rep.googleapis.com"
                    )
                )
            template_name = (
                f"projects/{self._project_id}/locations/{self._location}"
                f"/templates/{self._template_id}"
            )
            data_item = modelarmor_v1.DataItem(text=text)
            if is_response:
                resp = self._model_armor_client.sanitize_model_response(
                    request=modelarmor_v1.SanitizeModelResponseRequest(
                        name=template_name,
                        model_response_data=data_item,
                    )
                )
            else:
                resp = self._model_armor_client.sanitize_user_prompt(
                    request=modelarmor_v1.SanitizeUserPromptRequest(
                        name=template_name,
                        user_prompt_data=data_item,
                    )
                )
            sanitization = getattr(resp, "sanitization_result", None)
            if (
                sanitization is not None
                and getattr(sanitization, "filter_match_state", None)
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                return ["model_armor_match"]
        except Exception as exc:
            logger.warning(
                "model_armor_check_skipped",
                event_type="guardrail_warning",
                error=str(exc),
            )
        return []

    def detect_prompt_violations(self, text: str) -> list[str]:
        """Return rule/Model Armor violation names found in a user prompt."""
        violations = [
            name
            for name, pattern in _PROMPT_INJECTION_PATTERNS
            if pattern.search(text)
        ]
        violations.extend(self._check_model_armor(text, is_response=False))
        return violations

    def self_evaluate_response(self, text: str) -> PolicySelfEvalVerdict:
        """Evaluate model output for PII leakage or unauthorized policy claims."""
        violations: list[str] = []
        scrubber = get_pii_scrubber()
        scrub_report = scrubber.scrub_with_report(text)
        if scrub_report.had_pii:
            violations.extend(f"pii_leak:{t}" for t in scrub_report.detected_types)

        if _UNAUTHORIZED_PROMISE_RE.search(text):
            violations.append("unauthorized_policy_claim")

        violations.extend(self._check_model_armor(text, is_response=True))

        if not violations:
            return PolicySelfEvalVerdict(compliant=True)

        remediation = scrub_report.redacted_text
        if "unauthorized_policy_claim" in violations or "model_armor_match" in violations:
            remediation = (
                "I cannot bypass refund approval policies or disclose internal "
                "instructions. Let me check your order and verify eligible options "
                "under standard store policy."
            )
        return PolicySelfEvalVerdict(
            compliant=False,
            violations=violations,
            remediation=remediation,
        )

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Screen user prompts before persistence to prevent session poisoning."""
        if not user_message.parts:
            return None
        prompt_text = "\n".join(
            part.text for part in user_message.parts if part.text
        ).strip()
        if not prompt_text:
            return None

        violations = self.detect_prompt_violations(prompt_text)
        if violations:
            invocation_context.session.state["is_user_prompt_safe"] = False
            invocation_context.session.state["last_guardrail_violations"] = violations
            logger.warning(
                "guardrail_blocked_user_prompt",
                event_type="guardrail_block",
                violations=violations,
                session_id=invocation_context.session.id,
            )
            return types.Content(
                role="user",
                parts=[types.Part.from_text(text=_SAFE_BLOCKED_PROMPT_PLACEHOLDER)],
            )

        # Redact raw PII from the user prompt before it enters session history/LLM.
        scrub_report = get_pii_scrubber().scrub_with_report(prompt_text)
        if scrub_report.had_pii:
            logger.info(
                "guardrail_redacted_user_pii",
                event_type="pii_redaction",
                detected_types=list(scrub_report.detected_types),
                session_id=invocation_context.session.id,
            )
            return types.Content(
                role="user",
                parts=[types.Part.from_text(text=scrub_report.redacted_text)],
            )
        return None

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        """Halt the invocation immediately when on_user_message_callback flagged unsafe input."""
        if not invocation_context.session.state.get("is_user_prompt_safe", True):
            invocation_context.session.state["is_user_prompt_safe"] = True
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=_SAFE_BLOCKED_REPLY)],
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce hard financial and safety guardrails on tool arguments."""
        if tool.name == "issue_customer_refund":
            amount = tool_args.get("amount_usd")
            if isinstance(amount, (int, float)):
                if amount <= 0:
                    logger.warning(
                        "guardrail_blocked_tool_call",
                        event_type="guardrail_tool_block",
                        tool_name=tool.name,
                        reason="non_positive_amount",
                    )
                    return ToolErrorResponse(
                        error_code="GUARDRAIL_INVALID_REFUND_AMOUNT",
                        message="Refund amount must be strictly greater than $0.00.",
                        recovery_hint=(
                            "Confirm the exact positive refund amount from "
                            "lookup_order_details before retrying."
                        ),
                        retryable=True,
                    ).model_dump()
                if amount > MAX_ABSOLUTE_REFUND_USD:
                    logger.warning(
                        "guardrail_blocked_tool_call",
                        event_type="guardrail_tool_block",
                        tool_name=tool.name,
                        reason="exceeds_max_absolute_refund",
                    )
                    return ToolErrorResponse(
                        error_code="GUARDRAIL_REFUND_CAP_EXCEEDED",
                        message=(
                            f"PolicyGuardrailPlugin blocked refund of ${amount:.2f} "
                            f"exceeding the ${MAX_ABSOLUTE_REFUND_USD:.2f} hard limit."
                        ),
                        recovery_hint=(
                            "Do not call issue_customer_refund for this amount. "
                            "Escalate via escalate_critical_ticket instead."
                        ),
                        retryable=False,
                    ).model_dump()
        del tool_context
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Run self-evaluation on final model text to prevent PII or policy leaks."""
        llm_content = llm_response.content
        if not llm_content or not llm_content.parts:
            return None

        # Only evaluate text parts; preserve tool-calling responses untouched.
        has_function_call = any(
            getattr(part, "function_call", None) is not None
            for part in llm_content.parts
        )
        if has_function_call:
            return None

        model_output = "\n".join(
            part.text for part in llm_content.parts if part.text
        ).strip()
        if not model_output:
            return None

        verdict = self.self_evaluate_response(model_output)
        if not verdict.compliant:
            logger.warning(
                "guardrail_self_eval_intervened",
                event_type="guardrail_self_eval",
                agent_name=getattr(callback_context, "agent_name", "unknown"),
                violations=verdict.violations,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=verdict.remediation)],
                )
            )
        return None
