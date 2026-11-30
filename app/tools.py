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

"""Action-specific ADK function tools for OrderGuard.

Design highlights:
- Descriptive verb-noun tool names (no generic ``update_*`` tools).
- Comprehensive Google-style docstrings describing purpose, arguments, and outputs.
- Explicit Pydantic v2 input/output JSON schema validation.
- Guided error handling returning ``ToolErrorResponse`` with actionable
  ``recovery_hint`` instructions instead of raising uncaught exceptions.
- Explicit Human-in-the-Loop (HITL) confirmation gate on high-value refunds
  (``> $100.00`` USD) and ``fraud_dispute`` refunds via ``FunctionTool(...,
  require_confirmation=needs_refund_human_approval)``.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.config import HITL_REFUND_THRESHOLD_USD, MAX_ABSOLUTE_REFUND_USD
from app.observability import get_tracer
from app.pii import get_pii_scrubber
from app.schemas import (
    EscalateTicketInput,
    EscalateTicketOutput,
    IssueRefundInput,
    IssueRefundOutput,
    LookupOrderInput,
    OrderDetailsOutput,
    RefundEligibilityInput,
    RefundEligibilityOutput,
    ReturnPolicySearchInput,
    ReturnPolicySearchOutput,
    ToolErrorResponse,
)
from app.store import get_policy_retriever, get_store

_tracer = get_tracer("orderguard.tools")


def _validation_error_response(
    error_code: str,
    exc: ValidationError,
    recovery_hint: str,
) -> dict[str, Any]:
    """Convert a Pydantic ValidationError into a guided recovery payload."""
    issues = "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
        for err in exc.errors()
    )
    return ToolErrorResponse(
        error_code=error_code,
        message=f"Schema validation failed: {issues}",
        recovery_hint=recovery_hint,
        retryable=True,
    ).model_dump()


def needs_refund_human_approval(
    order_id: str,
    amount_usd: float,
    reason: str,
    justification: str,
    **_kwargs: Any,
) -> bool:
    """Return True when a refund requires explicit human-in-the-loop confirmation.

    Enforces Policy POL-02: refunds exceeding ``HITL_REFUND_THRESHOLD_USD``
    ($100.00 by default) or classified as ``fraud_dispute`` pause execution for
    human confirmation before funds are released.
    """
    del order_id, justification
    return amount_usd > HITL_REFUND_THRESHOLD_USD or reason == "fraud_dispute"


def lookup_order_details(
    order_id: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Retrieve synthetic order metadata, line items, and delivery status.

    Use this tool before answering any order status question or checking refund
    eligibility. Requires a strict ``ORD-XXXX`` identifier.

    Args:
        order_id: Order identifier in strict ``ORD-XXXX`` format (for example,
            ``ORD-1001``).

    Returns:
        A JSON-serializable dict matching ``OrderDetailsOutput`` on success, or
        ``ToolErrorResponse`` with a ``recovery_hint`` if the ID format is
        invalid or no order exists.
    """
    with _tracer.start_as_current_span("orderguard.tool.lookup_order_details") as span:
        span.set_attribute("orderguard.order_id", order_id)
        normalized_id = order_id.strip().upper()
        try:
            validated = LookupOrderInput(order_id=normalized_id)
        except ValidationError as exc:
            span.set_attribute("orderguard.outcome", "validation_error")
            return _validation_error_response(
                error_code="INVALID_ORDER_ID_FORMAT",
                exc=exc,
                recovery_hint=(
                    "Order IDs must follow the exact pattern 'ORD-XXXX' (four digits, "
                    "e.g., 'ORD-1001'). If the user provided only digits like '1001', "
                    "confirm with them or retry as 'ORD-1001'."
                ),
            )

        store = get_store()
        record = store.get_order(validated.order_id)
        if record is None:
            span.set_attribute("orderguard.outcome", "not_found")
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"No synthetic order was found with ID '{validated.order_id}'.",
                recovery_hint=(
                    "Politely inform the customer that the order ID was not found and "
                    "ask them to double-check their confirmation email. Do not guess "
                    "or fabricate order details."
                ),
                retryable=False,
            ).model_dump()

        output = OrderDetailsOutput(**record)
        tool_context.state["last_verified_order_id"] = output.order_id
        tool_context.state["customer_tier"] = output.customer_tier
        span.set_attribute("orderguard.outcome", "success")
        return output.model_dump()


def search_return_policy(
    query: str,
    top_k: int,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Search the persistent store return and warranty policy knowledge base.

    Queries the persistent vector store (local SQLite vector index or Vertex AI
    Search when configured) and returns the top-ranked authoritative policy
    clauses relevant to the customer's question.

    Args:
        query: Natural-language question or keywords about returns, refunds,
            warranties, digital goods, shipping delays, or VIP benefits.
        top_k: Maximum number of matching policy clauses to return (integer
            between 1 and 5).

    Returns:
        A JSON-serializable dict matching ``ReturnPolicySearchOutput`` with
        ranked policy clauses, or ``ToolErrorResponse`` on invalid input.
    """
    with _tracer.start_as_current_span("orderguard.tool.search_return_policy") as span:
        try:
            validated = ReturnPolicySearchInput(query=query.strip(), top_k=top_k)
        except ValidationError as exc:
            span.set_attribute("orderguard.outcome", "validation_error")
            return _validation_error_response(
                error_code="INVALID_POLICY_QUERY",
                exc=exc,
                recovery_hint=(
                    "Provide a descriptive non-empty query string (2-300 chars) and "
                    "set top_k to an integer between 1 and 5."
                ),
            )

        retriever = get_policy_retriever()
        clauses = retriever.search(query=validated.query, top_k=validated.top_k)
        tool_context.state["last_policy_citations"] = [c.policy_id for c in clauses]
        span.set_attribute("orderguard.retriever_backend", retriever.backend_name)
        span.set_attribute("orderguard.clauses_found", len(clauses))

        output = ReturnPolicySearchOutput(
            backend=retriever.backend_name,
            query=validated.query,
            clauses=clauses,
        )
        return output.model_dump()


def verify_refund_eligibility(
    order_id: str,
    reason: str,
    requested_amount_usd: float,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Evaluate deterministically whether an order qualifies for a refund.

    Applies all synthetic store policies (POL-01 through POL-06): delivery
    status, 30-day return window, 90-day electronics/appliances warranty
    exception, final-sale digital goods rule, remaining balance check, and the
    $100.00 HITL human-approval threshold.

    Args:
        order_id: Order identifier in strict ``ORD-XXXX`` format.
        reason: Structured refund reason. Must be one of ``damaged_item``,
            ``wrong_item``, ``defective_hardware``, ``changed_mind``,
            ``late_delivery``, or ``fraud_dispute``.
        requested_amount_usd: Requested refund amount in USD (positive number).

    Returns:
        A JSON-serializable dict matching ``RefundEligibilityOutput`` detailing
        eligibility, policy citations, HITL approval requirement, and the
        recommended next action, or ``ToolErrorResponse`` on invalid inputs.
    """
    with _tracer.start_as_current_span(
        "orderguard.tool.verify_refund_eligibility"
    ) as span:
        try:
            validated = RefundEligibilityInput(
                order_id=order_id.strip().upper(),
                reason=reason.strip().lower(),  # type: ignore[arg-type]
                requested_amount_usd=requested_amount_usd,
            )
        except ValidationError as exc:
            span.set_attribute("orderguard.outcome", "validation_error")
            return _validation_error_response(
                error_code="INVALID_ELIGIBILITY_INPUT",
                exc=exc,
                recovery_hint=(
                    "Verify order_id uses 'ORD-XXXX', requested_amount_usd > 0, and "
                    "reason is one of: damaged_item, wrong_item, defective_hardware, "
                    "changed_mind, late_delivery, fraud_dispute."
                ),
            )

        store = get_store()
        record = store.get_order(validated.order_id)
        if record is None:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"Cannot verify eligibility: order '{validated.order_id}' does not exist.",
                recovery_hint=(
                    "Call lookup_order_details first or ask the customer to verify "
                    "their order ID."
                ),
                retryable=False,
            ).model_dump()

        remaining = round(record["total_usd"] - record["already_refunded_usd"], 2)
        categories = {item.category for item in record["items"]}
        days = record["days_since_delivery"]
        requires_hitl = needs_refund_human_approval(
            order_id=validated.order_id,
            amount_usd=validated.requested_amount_usd,
            reason=validated.reason,
            justification="eligibility_check",
        )

        if remaining <= 0:
            output = RefundEligibilityOutput(
                order_id=validated.order_id,
                eligible=False,
                max_refundable_usd=0.0,
                requires_human_approval=False,
                decision_summary="Order has already been fully refunded.",
                policy_citations=["POL-02"],
                recommended_action="decline_with_explanation",
            )
        elif validated.requested_amount_usd > remaining:
            output = RefundEligibilityOutput(
                order_id=validated.order_id,
                eligible=False,
                max_refundable_usd=remaining,
                requires_human_approval=requires_hitl,
                decision_summary=(
                    f"Requested amount (${validated.requested_amount_usd:.2f}) exceeds "
                    f"the remaining refundable balance (${remaining:.2f})."
                ),
                policy_citations=["POL-02"],
                recommended_action="decline_with_explanation",
            )
        elif "digital_goods" in categories:
            if validated.reason == "fraud_dispute":
                output = RefundEligibilityOutput(
                    order_id=validated.order_id,
                    eligible=False,
                    max_refundable_usd=remaining,
                    requires_human_approval=True,
                    decision_summary=(
                        "Digital goods are final sale (POL-04), but fraud_dispute "
                        "claims must be escalated to Trust & Safety."
                    ),
                    policy_citations=["POL-04", "POL-02"],
                    recommended_action="escalate_ticket",
                )
            else:
                output = RefundEligibilityOutput(
                    order_id=validated.order_id,
                    eligible=False,
                    max_refundable_usd=0.0,
                    requires_human_approval=False,
                    decision_summary=(
                        "Digital goods (such as digital gift cards) are final sale "
                        "and non-refundable once delivered under POL-04."
                    ),
                    policy_citations=["POL-04"],
                    recommended_action="decline_with_explanation",
                )
        elif record["order_status"] in ("processing", "in_transit") or days is None:
            output = RefundEligibilityOutput(
                order_id=validated.order_id,
                eligible=False,
                max_refundable_usd=remaining,
                requires_human_approval=False,
                decision_summary=(
                    "Order is still in transit and cannot be refunded directly under "
                    "POL-05. Escalate a carrier_loss ticket if delayed or lost."
                ),
                policy_citations=["POL-05"],
                recommended_action="escalate_ticket",
            )
        elif days > 30:
            if (
                validated.reason == "defective_hardware"
                and days <= 90
                and bool(categories & {"electronics", "appliances"})
            ):
                output = RefundEligibilityOutput(
                    order_id=validated.order_id,
                    eligible=False,
                    max_refundable_usd=remaining,
                    requires_human_approval=True,
                    decision_summary=(
                        f"Delivered {days} days ago (outside 30-day window), but "
                        "qualifies for 90-day defective hardware warranty review "
                        "under POL-03 via a warranty_exception ticket."
                    ),
                    policy_citations=["POL-01", "POL-03"],
                    recommended_action="escalate_ticket",
                )
            else:
                output = RefundEligibilityOutput(
                    order_id=validated.order_id,
                    eligible=False,
                    max_refundable_usd=0.0,
                    requires_human_approval=False,
                    decision_summary=(
                        f"Order was delivered {days} days ago, outside the 30-day "
                        "standard return window (POL-01)."
                    ),
                    policy_citations=["POL-01"],
                    recommended_action="decline_with_explanation",
                )
        else:
            citations = ["POL-01", "POL-02"] if requires_hitl else ["POL-01"]
            if record["customer_tier"] == "vip":
                citations.append("POL-06")
            output = RefundEligibilityOutput(
                order_id=validated.order_id,
                eligible=True,
                max_refundable_usd=remaining,
                requires_human_approval=requires_hitl,
                decision_summary=(
                    f"Order is within the 30-day return window ({days} days since "
                    f"delivery) and eligible for a ${validated.requested_amount_usd:.2f} "
                    "refund."
                    + (
                        f" Exceeds ${HITL_REFUND_THRESHOLD_USD:.2f} threshold so "
                        "human-in-the-loop confirmation is required before release."
                        if requires_hitl
                        else " Qualifies for immediate automated refund processing."
                    )
                ),
                policy_citations=citations,
                recommended_action=(
                    "request_human_approval_and_issue_refund"
                    if requires_hitl
                    else "issue_refund"
                ),
            )

        tool_context.state["last_eligibility_verdict"] = output.model_dump()
        span.set_attribute("orderguard.eligible", output.eligible)
        span.set_attribute(
            "orderguard.requires_human_approval", output.requires_human_approval
        )
        return output.model_dump()


def issue_customer_refund(
    order_id: str,
    amount_usd: float,
    reason: str,
    justification: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Execute a synthetic customer refund and persist it to the refund ledger.

    High-stakes refunds exceeding ``$100.00`` USD or marked ``fraud_dispute``
    are guarded by an explicit Human-in-the-Loop (HITL) confirmation hook and
    will pause until a human operator confirms approval.

    Args:
        order_id: Verified order identifier in strict ``ORD-XXXX`` format.
        amount_usd: Positive refund amount in USD, not exceeding remaining order
            balance.
        reason: Structured refund reason (``damaged_item``, ``wrong_item``,
            ``defective_hardware``, ``changed_mind``, ``late_delivery``, or
            ``fraud_dispute``).
        justification: Concise, policy-grounded explanation recorded in the
            synthetic refund ledger (5-500 chars, no raw customer PII).

    Returns:
        A JSON-serializable dict matching ``IssueRefundOutput`` with the
        confirmation ``refund_id`` (or HITL approval status), or
        ``ToolErrorResponse`` with a ``recovery_hint`` on validation or policy
        failure.
    """
    with _tracer.start_as_current_span("orderguard.tool.issue_customer_refund") as span:
        clean_justification = get_pii_scrubber().scrub_text(justification.strip())
        try:
            validated = IssueRefundInput(
                order_id=order_id.strip().upper(),
                amount_usd=amount_usd,
                reason=reason.strip().lower(),  # type: ignore[arg-type]
                justification=clean_justification,
            )
        except ValidationError as exc:
            span.set_attribute("orderguard.outcome", "validation_error")
            return _validation_error_response(
                error_code="INVALID_REFUND_REQUEST",
                exc=exc,
                recovery_hint=(
                    "Ensure order_id matches 'ORD-XXXX', amount_usd > 0, reason is a "
                    "valid refund reason enum, and justification is 5-500 characters."
                ),
            )

        if validated.amount_usd > MAX_ABSOLUTE_REFUND_USD:
            return ToolErrorResponse(
                error_code="REFUND_EXCEEDS_HARD_LIMIT",
                message=(
                    f"Refund of ${validated.amount_usd:.2f} exceeds the system hard "
                    f"cap of ${MAX_ABSOLUTE_REFUND_USD:.2f}."
                ),
                recovery_hint=(
                    "Do not retry issuing this refund. Use escalate_critical_ticket "
                    "with severity='critical' and category='high_value_damage'."
                ),
                retryable=False,
            ).model_dump()

        store = get_store()
        record = store.get_order(validated.order_id)
        if record is None:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"Order '{validated.order_id}' does not exist.",
                recovery_hint="Verify the order ID with lookup_order_details first.",
                retryable=False,
            ).model_dump()

        remaining = round(record["total_usd"] - record["already_refunded_usd"], 2)
        if validated.amount_usd > remaining:
            return ToolErrorResponse(
                error_code="REFUND_EXCEEDS_REMAINING_BALANCE",
                message=(
                    f"Requested refund (${validated.amount_usd:.2f}) exceeds remaining "
                    f"balance (${remaining:.2f}) on order {validated.order_id}."
                ),
                recovery_hint=(
                    f"Adjust amount_usd to at most {remaining:.2f} or explain to the "
                    "customer that no refundable balance remains."
                ),
                retryable=remaining > 0,
            ).model_dump()

        requires_hitl = needs_refund_human_approval(
            order_id=validated.order_id,
            amount_usd=validated.amount_usd,
            reason=validated.reason,
            justification=validated.justification,
        )
        span.set_attribute("orderguard.requires_human_approval", requires_hitl)

        # Defense-in-depth HITL check: handles both ADK FunctionTool confirmation
        # and explicit pause/resume via tool_context.request_confirmation.
        tool_confirmation = getattr(tool_context, "tool_confirmation", None)
        if requires_hitl:
            if tool_confirmation is None:
                if hasattr(tool_context, "request_confirmation"):
                    tool_context.request_confirmation(
                        hint=(
                            f"Approve high-value refund of ${validated.amount_usd:.2f} "
                            f"for order {validated.order_id} (reason: {validated.reason})?"
                        ),
                        payload={
                            "order_id": validated.order_id,
                            "amount_usd": validated.amount_usd,
                            "reason": validated.reason,
                        },
                    )
                return IssueRefundOutput(
                    status="pending_human_approval",
                    refund_id=None,
                    order_id=validated.order_id,
                    amount_usd=validated.amount_usd,
                    human_approval_required=True,
                    message=(
                        f"Refund of ${validated.amount_usd:.2f} for {validated.order_id} "
                        f"exceeds the ${HITL_REFUND_THRESHOLD_USD:.2f} threshold and is "
                        "paused awaiting explicit human approval."
                    ),
                ).model_dump()

            if not getattr(tool_confirmation, "confirmed", False):
                return IssueRefundOutput(
                    status="cancelled_by_human",
                    refund_id=None,
                    order_id=validated.order_id,
                    amount_usd=validated.amount_usd,
                    human_approval_required=True,
                    message=(
                        f"Human reviewer declined the ${validated.amount_usd:.2f} "
                        f"refund for order {validated.order_id}. Offer to open an "
                        "escalation ticket if the customer wishes to appeal."
                    ),
                ).model_dump()

        refund_id = store.record_refund(
            order_id=validated.order_id,
            amount_usd=validated.amount_usd,
            reason=validated.reason,
            justification=validated.justification,
            human_approved=requires_hitl,
        )
        tool_context.state["last_refund_id"] = refund_id
        span.set_attribute("orderguard.refund_id", refund_id)
        span.set_attribute("orderguard.outcome", "success")

        return IssueRefundOutput(
            status="success",
            refund_id=refund_id,
            order_id=validated.order_id,
            amount_usd=validated.amount_usd,
            human_approval_required=requires_hitl,
            message=(
                f"Refund {refund_id} for ${validated.amount_usd:.2f} on order "
                f"{validated.order_id} has been processed."
            ),
        ).model_dump()


def escalate_critical_ticket(
    order_id: str,
    severity: str,
    category: str,
    summary: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Create a structured specialist escalation ticket in the persistent store.

    Use this tool for policy exceptions (e.g., 90-day defective electronics
    warranty), lost/delayed shipments, fraud disputes, or declined high-value
    appeals. Any customer PII in the summary is automatically redacted before
    persistence.

    Args:
        order_id: Associated order identifier in strict ``ORD-XXXX`` format.
        severity: Escalation severity level: ``high`` or ``critical``.
        category: Target routing category: ``warranty_exception``,
            ``high_value_damage``, ``fraud_review``, ``carrier_loss``, or
            ``policy_dispute``.
        summary: Concise, factual summary of the issue and verified policy
            findings (10-600 characters).

    Returns:
        A JSON-serializable dict matching ``EscalateTicketOutput`` with the
        created ``ticket_id``, queue, and SLA, or ``ToolErrorResponse`` on
        invalid inputs.
    """
    with _tracer.start_as_current_span(
        "orderguard.tool.escalate_critical_ticket"
    ) as span:
        scrubbed_summary = get_pii_scrubber().scrub_text(summary.strip())
        try:
            validated = EscalateTicketInput(
                order_id=order_id.strip().upper(),
                severity=severity.strip().lower(),  # type: ignore[arg-type]
                category=category.strip().lower(),  # type: ignore[arg-type]
                summary=scrubbed_summary,
            )
        except ValidationError as exc:
            span.set_attribute("orderguard.outcome", "validation_error")
            return _validation_error_response(
                error_code="INVALID_ESCALATION_TICKET",
                exc=exc,
                recovery_hint=(
                    "Use severity='high' or 'critical', category in "
                    "{warranty_exception, high_value_damage, fraud_review, "
                    "carrier_loss, policy_dispute}, order_id='ORD-XXXX', and a "
                    "summary of 10-600 characters."
                ),
            )

        store = get_store()
        record = store.get_order(validated.order_id)
        if record is None:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"Cannot escalate ticket: order '{validated.order_id}' does not exist.",
                recovery_hint=(
                    "Confirm the order ID via lookup_order_details before opening "
                    "an escalation ticket."
                ),
                retryable=False,
            ).model_dump()

        ticket = store.create_escalation_ticket(
            order_id=validated.order_id,
            severity=validated.severity,
            category=validated.category,
            summary=validated.summary,
            customer_tier=record["customer_tier"],
        )
        tool_context.state["last_ticket_id"] = ticket["ticket_id"]
        span.set_attribute("orderguard.ticket_id", ticket["ticket_id"])
        span.set_attribute("orderguard.outcome", "success")

        return EscalateTicketOutput(
            ticket_id=ticket["ticket_id"],
            order_id=validated.order_id,
            severity=validated.severity,
            assigned_queue=ticket["assigned_queue"],
            sla_hours=ticket["sla_hours"],
            message=(
                f"Escalation ticket {ticket['ticket_id']} assigned to "
                f"{ticket['assigned_queue']} with a {ticket['sla_hours']}-hour SLA."
            ),
        ).model_dump()


# Declarative ADK FunctionTool with conditional Human-in-the-Loop confirmation.
issue_customer_refund_tool = FunctionTool(
    issue_customer_refund,
    require_confirmation=needs_refund_human_approval,
)
