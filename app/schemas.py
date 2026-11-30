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

"""Explicit Pydantic v2 input/output JSON schemas for all OrderGuard tools.

Using strict input and output schemas constrains LLM arguments, guarantees
predictable JSON contracts, and produces clear validation errors that tools
translate into actionable recovery hints.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RefundReason = Literal[
    "damaged_item",
    "wrong_item",
    "defective_hardware",
    "changed_mind",
    "late_delivery",
    "fraud_dispute",
]

TicketSeverity = Literal["high", "critical"]

TicketCategory = Literal[
    "warranty_exception",
    "high_value_damage",
    "fraud_review",
    "carrier_loss",
    "policy_dispute",
]


class ToolErrorResponse(BaseModel):
    """Structured error response providing guided recovery instructions to the LLM."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = Field(
        default="error",
        description="Fixed status discriminator indicating tool failure.",
    )
    error_code: str = Field(
        description="Machine-readable error category (e.g., INVALID_ORDER_ID_FORMAT)."
    )
    message: str = Field(
        description="Human-readable explanation of why the tool call failed."
    )
    recovery_hint: str = Field(
        description="Concrete next-step instruction guiding the LLM how to recover."
    )
    retryable: bool = Field(
        default=True,
        description="Whether retrying with corrected arguments can succeed.",
    )


class LookupOrderInput(BaseModel):
    """Input schema for ``lookup_order_details``."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}$",
        description="Synthetic order identifier in strict ORD-XXXX format (e.g., ORD-1001).",
    )


class OrderLineItem(BaseModel):
    """Single purchased line item inside an order."""

    model_config = ConfigDict(extra="forbid")

    sku: str = Field(description="Synthetic product SKU.")
    name: str = Field(description="Human-readable item name.")
    category: str = Field(
        description="Merchandise category (electronics, home_goods, apparel, appliances, digital_goods)."
    )
    quantity: int = Field(ge=1, description="Number of units purchased.")
    unit_price_usd: float = Field(gt=0, description="Unit price in USD.")


class OrderDetailsOutput(BaseModel):
    """Output schema for ``lookup_order_details``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    order_id: str = Field(description="Verified order identifier.")
    customer_tier: Literal["standard", "plus", "vip"] = Field(
        description="Synthetic loyalty tier affecting policy benefits."
    )
    order_status: Literal["processing", "in_transit", "delivered", "refunded"] = Field(
        description="Current fulfillment state of the order."
    )
    days_since_delivery: int | None = Field(
        default=None,
        description="Days elapsed since delivery, or None if not yet delivered.",
    )
    total_usd: float = Field(gt=0, description="Total order amount in USD.")
    already_refunded_usd: float = Field(
        ge=0, description="Amount already refunded on this order in USD."
    )
    carrier: str = Field(description="Synthetic shipping carrier name.")
    estimated_delivery: str = Field(
        description="Delivery date or estimated delivery window."
    )
    items: list[OrderLineItem] = Field(description="Purchased line items.")


class ReturnPolicySearchInput(BaseModel):
    """Input schema for ``search_return_policy``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=2,
        max_length=300,
        description="Natural-language return, refund, or warranty policy question.",
    )
    top_k: int = Field(
        ge=1,
        le=5,
        description="Maximum number of ranked policy clauses to return (1-5).",
    )


class PolicyClause(BaseModel):
    """Single policy document section retrieved from the vector store."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(description="Unique policy clause identifier (e.g., POL-01).")
    title: str = Field(description="Policy section title.")
    category: str = Field(description="Merchandise or workflow category.")
    content: str = Field(description="Authoritative synthetic policy text.")
    similarity_score: float = Field(
        ge=0.0, le=1.0, description="Normalized relevance score (0.0-1.0)."
    )


class ReturnPolicySearchOutput(BaseModel):
    """Output schema for ``search_return_policy``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    backend: Literal["sqlite_vector", "vertex_ai_search"] = Field(
        description="Persistent retrieval backend that served the query."
    )
    query: str = Field(description="Normalized query string executed.")
    clauses: list[PolicyClause] = Field(
        description="Ranked list of matching policy clauses."
    )


class RefundEligibilityInput(BaseModel):
    """Input schema for ``verify_refund_eligibility``."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}$",
        description="Synthetic order ID in ORD-XXXX format.",
    )
    reason: RefundReason = Field(
        description="Structured customer refund reason category."
    )
    requested_amount_usd: float = Field(
        gt=0,
        description="Requested refund amount in USD (must be > 0).",
    )


class RefundEligibilityOutput(BaseModel):
    """Output schema for ``verify_refund_eligibility``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    order_id: str = Field(description="Verified order identifier.")
    eligible: bool = Field(description="Whether the order qualifies for a refund.")
    max_refundable_usd: float = Field(
        ge=0, description="Maximum remaining refundable balance in USD."
    )
    requires_human_approval: bool = Field(
        description="True when refund exceeds HITL threshold or requires manual review."
    )
    decision_summary: str = Field(
        description="Clear explanation of how policy rules apply to this order."
    )
    policy_citations: list[str] = Field(
        description="List of policy IDs applied during verification."
    )
    recommended_action: Literal[
        "issue_refund",
        "request_human_approval_and_issue_refund",
        "escalate_ticket",
        "decline_with_explanation",
    ] = Field(description="Next workflow step recommended by policy rules.")


class IssueRefundInput(BaseModel):
    """Input schema for ``issue_customer_refund``."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}$",
        description="Synthetic order ID in ORD-XXXX format.",
    )
    amount_usd: float = Field(
        gt=0,
        description="Refund amount in USD (must not exceed remaining order balance).",
    )
    reason: RefundReason = Field(
        description="Structured reason code for the refund audit trail."
    )
    justification: str = Field(
        min_length=5,
        max_length=500,
        description="Concise policy-grounded justification for the refund ledger.",
    )


class IssueRefundOutput(BaseModel):
    """Output schema for ``issue_customer_refund``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "pending_human_approval", "cancelled_by_human"] = Field(
        description="Execution status of the refund operation."
    )
    refund_id: str | None = Field(
        default=None,
        description="Synthetic refund confirmation ID (e.g., REF-1001) once issued.",
    )
    order_id: str = Field(description="Order ID associated with the refund.")
    amount_usd: float = Field(gt=0, description="Refund amount in USD.")
    human_approval_required: bool = Field(
        description="Whether this refund crossed the HITL confirmation gate."
    )
    message: str = Field(
        description="Human-readable confirmation or approval-gate status."
    )


class EscalateTicketInput(BaseModel):
    """Input schema for ``escalate_critical_ticket``."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}$",
        description="Synthetic order ID in ORD-XXXX format.",
    )
    severity: TicketSeverity = Field(
        description="Escalation severity level ('high' or 'critical')."
    )
    category: TicketCategory = Field(
        description="Structured escalation queue category."
    )
    summary: str = Field(
        min_length=10,
        max_length=600,
        description="Concise PII-free summary of the customer issue and findings.",
    )


class EscalateTicketOutput(BaseModel):
    """Output schema for ``escalate_critical_ticket``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    ticket_id: str = Field(description="Synthetic escalation ticket identifier.")
    order_id: str = Field(description="Associated synthetic order ID.")
    severity: TicketSeverity = Field(description="Recorded severity level.")
    assigned_queue: str = Field(description="Target specialist review queue.")
    sla_hours: int = Field(gt=0, description="Response SLA in hours.")
    message: str = Field(description="Confirmation message for the customer.")


class PolicySelfEvalVerdict(BaseModel):
    """Structured schema for guardrail self-evaluation of model outputs."""

    model_config = ConfigDict(extra="forbid")

    compliant: bool = Field(
        description="True if the model response satisfies all OrderGuard policies."
    )
    violations: list[str] = Field(
        default_factory=list,
        description="List of policy or PII violations detected, if any.",
    )
    remediation: str = Field(
        default="",
        description="Suggested safe rewrite if non-compliant.",
    )


def export_tool_json_schemas() -> dict[str, dict[str, Any]]:
    """Export explicit JSON Schemas for all tool inputs and outputs."""
    models = {
        "lookup_order_details.input": LookupOrderInput,
        "lookup_order_details.output": OrderDetailsOutput,
        "search_return_policy.input": ReturnPolicySearchInput,
        "search_return_policy.output": ReturnPolicySearchOutput,
        "verify_refund_eligibility.input": RefundEligibilityInput,
        "verify_refund_eligibility.output": RefundEligibilityOutput,
        "issue_customer_refund.input": IssueRefundInput,
        "issue_customer_refund.output": IssueRefundOutput,
        "escalate_critical_ticket.input": EscalateTicketInput,
        "escalate_critical_ticket.output": EscalateTicketOutput,
        "tool_error": ToolErrorResponse,
    }
    return {name: model.model_json_schema() for name, model in models.items()}
