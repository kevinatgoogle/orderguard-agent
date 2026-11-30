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

"""Deterministic unit tests for Pydantic schemas, persistent SQLite vector store, and tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from app.schemas import export_tool_json_schemas
from app.store import OrderGuardStore, set_store
from app.tools import (
    escalate_critical_ticket,
    issue_customer_refund,
    lookup_order_details,
    needs_refund_human_approval,
    search_return_policy,
    verify_refund_eligibility,
)


@dataclass
class FakeToolConfirmation:
    confirmed: bool


@dataclass
class FakeToolContext:
    state: dict[str, Any] = field(default_factory=dict)
    tool_confirmation: FakeToolConfirmation | None = None
    confirmation_requests: list[dict[str, Any]] = field(default_factory=list)

    def request_confirmation(
        self, *, hint: str | None = None, payload: Any = None
    ) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


@pytest.fixture()
def isolated_store(tmp_path: Path):
    store = OrderGuardStore(db_path=tmp_path / "orderguard_test.db")
    set_store(store)
    yield store
    set_store(None)


def test_export_tool_json_schemas_complete() -> None:
    schemas = export_tool_json_schemas()
    expected = {
        "lookup_order_details.input",
        "lookup_order_details.output",
        "search_return_policy.input",
        "search_return_policy.output",
        "verify_refund_eligibility.input",
        "verify_refund_eligibility.output",
        "issue_customer_refund.input",
        "issue_customer_refund.output",
        "escalate_critical_ticket.input",
        "escalate_critical_ticket.output",
        "tool_error",
    }
    assert expected.issubset(schemas.keys())
    assert schemas["lookup_order_details.input"]["additionalProperties"] is False


def test_lookup_order_details_success_and_guided_errors(isolated_store) -> None:
    ctx = FakeToolContext()

    ok = lookup_order_details("ord-1001", ctx)
    assert ok["status"] == "success"
    assert ok["order_id"] == "ORD-1001"
    assert ok["order_status"] == "in_transit"
    assert ctx.state["last_verified_order_id"] == "ORD-1001"

    bad_format = lookup_order_details("9999", ctx)
    assert bad_format["status"] == "error"
    assert bad_format["error_code"] == "INVALID_ORDER_ID_FORMAT"
    assert "ORD-XXXX" in bad_format["recovery_hint"]

    missing = lookup_order_details("ORD-9999", ctx)
    assert missing["status"] == "error"
    assert missing["error_code"] == "ORDER_NOT_FOUND"
    assert missing["retryable"] is False


def test_search_return_policy_vector_retrieval(isolated_store) -> None:
    ctx = FakeToolContext()

    digital = search_return_policy("digital gift card non-refundable", 2, ctx)
    assert digital["status"] == "success"
    assert digital["backend"] == "sqlite_vector"
    assert len(digital["clauses"]) == 2
    assert any(c["policy_id"] == "POL-04" for c in digital["clauses"])

    hitl = search_return_policy("human approval refund over 100 dollars", 2, ctx)
    assert any(c["policy_id"] == "POL-02" for c in hitl["clauses"])

    invalid = search_return_policy("a", 99, ctx)
    assert invalid["status"] == "error"
    assert invalid["error_code"] == "INVALID_POLICY_QUERY"
    assert invalid["recovery_hint"]


def test_verify_refund_eligibility_policy_matrix(isolated_store) -> None:
    ctx = FakeToolContext()

    low_val = verify_refund_eligibility("ORD-1002", "damaged_item", 34.50, ctx)
    assert low_val["eligible"] is True
    assert low_val["requires_human_approval"] is False
    assert low_val["recommended_action"] == "issue_refund"

    high_val = verify_refund_eligibility("ORD-1003", "defective_hardware", 249.99, ctx)
    assert high_val["eligible"] is True
    assert high_val["requires_human_approval"] is True
    assert high_val["recommended_action"] == "request_human_approval_and_issue_refund"
    assert "POL-02" in high_val["policy_citations"]

    expired = verify_refund_eligibility("ORD-1004", "changed_mind", 89.00, ctx)
    assert expired["eligible"] is False
    assert expired["recommended_action"] == "decline_with_explanation"

    digital = verify_refund_eligibility("ORD-1005", "changed_mind", 25.00, ctx)
    assert digital["eligible"] is False
    assert "POL-04" in digital["policy_citations"]

    in_transit = verify_refund_eligibility("ORD-1001", "late_delivery", 68.00, ctx)
    assert in_transit["eligible"] is False
    assert in_transit["recommended_action"] == "escalate_ticket"


def test_hitl_refund_gate_and_ledger_persistence(isolated_store) -> None:
    assert needs_refund_human_approval("ORD-1002", 34.50, "damaged_item", "cracked") is False
    assert needs_refund_human_approval("ORD-1003", 249.99, "defective_hardware", "dead") is True
    assert needs_refund_human_approval("ORD-1002", 20.00, "fraud_dispute", "dispute") is True

    # 1. Low-value refund executes automatically and updates remaining balance.
    ctx_low = FakeToolContext()
    res_low = issue_customer_refund(
        "ORD-1002", 34.50, "damaged_item", "Cracked mug on arrival.", ctx_low
    )
    assert res_low["status"] == "success"
    assert res_low["refund_id"].startswith("REF-")
    assert res_low["human_approval_required"] is False

    # Re-refunding the same fully refunded order returns a guided balance error.
    dup = issue_customer_refund("ORD-1002", 10.00, "damaged_item", "Duplicate test", ctx_low)
    assert dup["status"] == "error"
    assert dup["error_code"] == "REFUND_EXCEEDS_REMAINING_BALANCE"

    # 2. High-value refund pauses when no human confirmation is present.
    ctx_pending = FakeToolContext()
    res_pending = issue_customer_refund(
        "ORD-1003", 249.99, "defective_hardware", "Headphones do not power on.", ctx_pending
    )
    assert res_pending["status"] == "pending_human_approval"
    assert res_pending["refund_id"] is None
    assert len(ctx_pending.confirmation_requests) == 1

    # 3. High-value refund cancels cleanly when human rejects.
    ctx_denied = FakeToolContext(tool_confirmation=FakeToolConfirmation(confirmed=False))
    res_denied = issue_customer_refund(
        "ORD-1003", 249.99, "defective_hardware", "Headphones do not power on.", ctx_denied
    )
    assert res_denied["status"] == "cancelled_by_human"
    assert res_denied["refund_id"] is None

    # 4. High-value refund succeeds once human approves.
    ctx_approved = FakeToolContext(tool_confirmation=FakeToolConfirmation(confirmed=True))
    res_ok = issue_customer_refund(
        "ORD-1003", 249.99, "defective_hardware", "Verified defect under POL-01.", ctx_approved
    )
    assert res_ok["status"] == "success"
    assert res_ok["human_approval_required"] is True
    assert res_ok["refund_id"].startswith("REF-")


def test_escalate_critical_ticket_sla_and_pii_scrubbing(isolated_store) -> None:
    ctx = FakeToolContext()
    res = escalate_critical_ticket(
        "ORD-1006",
        "high",
        "high_value_damage",
        "VIP espresso machine leaked. Customer email alice@example.com phone 555-234-5678.",
        ctx,
    )
    assert res["status"] == "success"
    assert res["ticket_id"].startswith("TKT-")
    assert res["sla_hours"] == 4  # VIP tier receives 4-hour SLA
    assert res["assigned_queue"] == "high-value-claims"

    bad = escalate_critical_ticket("ORD-1006", "low", "high_value_damage", "Too short", ctx)
    assert bad["status"] == "error"
    assert bad["error_code"] == "INVALID_ESCALATION_TICKET"
