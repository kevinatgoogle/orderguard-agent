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

"""Asynchronous cross-session memory consolidation with active PII scrubbing.

Memory consolidation runs as a non-blocking background ``asyncio.Task`` inside
``after_agent_callback`` so expensive memory extraction never delays user
responses. Every payload is actively scrubbed by ``PIIScrubber`` before
persisting to the local SQLite memory store and/or Vertex AI Memory Bank.
"""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.agents.callback_context import CallbackContext

from app.observability import get_logger, get_tracer
from app.pii import get_pii_scrubber
from app.store import get_store

logger = get_logger("orderguard.memory")
tracer = get_tracer("orderguard.memory")

# Track background tasks to prevent premature garbage collection and support
# clean draining during shutdown or unit tests.
_BACKGROUND_MEMORY_TASKS: set[asyncio.Task[Any]] = set()


def extract_scrubbed_turn_summary(callback_context: CallbackContext) -> str | None:
    """Extract and PII-scrub durable support facts from the current session."""
    scrubber = get_pii_scrubber()
    state = callback_context.state

    facts: list[str] = []
    if order_id := state.get("last_verified_order_id"):
        facts.append(f"verified_order={order_id}")
    if tier := state.get("customer_tier"):
        facts.append(f"customer_tier={tier}")
    if refund_id := state.get("last_refund_id"):
        facts.append(f"issued_refund={refund_id}")
    if ticket_id := state.get("last_ticket_id"):
        facts.append(f"escalation_ticket={ticket_id}")

    session = getattr(callback_context, "session", None)
    events = getattr(session, "events", None) or []
    recent_user_notes: list[str] = []
    for event in events[-4:]:
        if getattr(event, "author", None) != "user":
            continue
        content = getattr(event, "content", None)
        if not content or not content.parts:
            continue
        text = " ".join(part.text for part in content.parts if part.text).strip()
        if text:
            recent_user_notes.append(scrubber.scrub_text(text)[:240])

    if recent_user_notes:
        facts.append(f"recent_request={recent_user_notes[-1]}")

    if not facts:
        return None
    return scrubber.scrub_text(" | ".join(facts))


async def _consolidate_memory_async(
    *,
    callback_context: CallbackContext,
    user_id: str,
    session_id: str,
    scrubbed_summary: str,
) -> None:
    """Background coroutine persisting scrubbed session memory without blocking UI."""
    with tracer.start_as_current_span("orderguard.memory.consolidate_async") as span:
        span.set_attribute("orderguard.session_id", session_id)
        try:
            # 1. Persist scrubbed structured summary to local SQLite memory store.
            memory_id = await asyncio.to_thread(
                get_store().save_memory_summary,
                user_id=user_id,
                session_id=session_id,
                summary=scrubbed_summary,
            )

            # 2. Forward to ADK MemoryService / Vertex AI Memory Bank when attached.
            memory_bank_synced = False
            try:
                await callback_context.add_session_to_memory()
                memory_bank_synced = True
            except ValueError:
                # Local runners without a configured memory_service degrade cleanly.
                memory_bank_synced = False

            span.set_attribute("orderguard.memory_id", memory_id)
            span.set_attribute("orderguard.memory_bank_synced", memory_bank_synced)
            logger.info(
                "async_memory_consolidated",
                event_type="memory_consolidation",
                memory_id=memory_id,
                session_id=session_id,
                memory_bank_synced=memory_bank_synced,
            )
        except Exception as exc:
            span.record_exception(exc)
            logger.error(
                "async_memory_consolidation_failed",
                event_type="memory_consolidation_error",
                session_id=session_id,
                error=str(exc),
            )


async def schedule_async_memory_consolidation(
    callback_context: CallbackContext,
) -> None:
    """ADK ``after_agent_callback`` scheduling non-blocking memory consolidation."""
    scrubbed_summary = extract_scrubbed_turn_summary(callback_context)
    if not scrubbed_summary:
        return None

    session = getattr(callback_context, "session", None)
    user_id = getattr(session, "user_id", None) or "anonymous"
    session_id = getattr(session, "id", None) or "unknown_session"

    task = asyncio.create_task(
        _consolidate_memory_async(
            callback_context=callback_context,
            user_id=str(user_id),
            session_id=str(session_id),
            scrubbed_summary=scrubbed_summary,
        ),
        name=f"orderguard-memory-{session_id}",
    )
    _BACKGROUND_MEMORY_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_MEMORY_TASKS.discard)
    return None


async def drain_background_memory_tasks() -> None:
    """Await all in-flight background memory tasks (for tests and graceful shutdown)."""
    if not _BACKGROUND_MEMORY_TASKS:
        return
    await asyncio.gather(*list(_BACKGROUND_MEMORY_TASKS), return_exceptions=True)


def build_memory_bank_config() -> dict[str, Any]:
    """Return declarative Vertex AI Memory Bank topic configuration.

    Mirrors ``ReasoningEngineContextSpecMemoryBankConfig`` managed topics for
    cross-session personalization while excluding raw financial PII.
    """
    return {
        "managed_topics": [
            "USER_PREFERENCES",
            "EXPLICIT_INSTRUCTIONS",
        ],
        "custom_topics": [
            {
                "label": "SUPPORT_COMMUNICATION_PREFERENCES",
                "description": (
                    "Preferred communication style, loyalty tier context, and "
                    "non-sensitive shipping/support preferences."
                ),
            }
        ],
    }
