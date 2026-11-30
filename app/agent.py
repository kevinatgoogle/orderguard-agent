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

"""OrderGuard multi-agent orchestration and ADK App assembly.

Architecture (Coordinator + Specialist + Runner-Wide Plugins):
- ``orderguard_coordinator`` (Gemini Flash): fast intake, order lookup, vector
  policy search, cross-session memory recall, and delegation.
- ``refund_resolution_specialist`` (Gemini Pro): complex refund adjudication,
  policy reasoning, HITL-gated refund issuance, and priority escalation.
- ``App`` attaches ``PolicyGuardrailPlugin`` and ``ObservabilityPlugin``,
  token-based ``EventsCompactionConfig``, ``ContextCacheConfig``, and
  ``ResumabilityConfig(is_resumable=True)`` for durable HITL pause/resume.
"""

from __future__ import annotations

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App, ResumabilityConfig
from google.adk.tools.preload_memory_tool import PreloadMemoryTool

from app.compaction import build_compaction_config, build_context_cache_config
from app.config import (
    DEFAULT_FLASH_MODEL,
    build_generation_config,
    build_routed_model,
)
from app.memory import schedule_async_memory_consolidation
from app.observability import configure_observability
from app.plugins import ObservabilityPlugin, PolicyGuardrailPlugin
from app.prompts import COORDINATOR_INSTRUCTION, REFUND_SPECIALIST_INSTRUCTION
from app.store import get_store
from app.tools import (
    escalate_critical_ticket,
    issue_customer_refund_tool,
    lookup_order_details,
    search_return_policy,
    verify_refund_eligibility,
)

# Preserved reference constant matching scaffolded Flash default.
MODEL = DEFAULT_FLASH_MODEL

configure_observability()


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Initialize required template keys and preload persisted SQLite memories."""
    state = callback_context.state
    state.setdefault("customer_tier", "unknown")
    state.setdefault("last_verified_order_id", "none")

    if "prior_memory_summary" not in state:
        session = getattr(callback_context, "session", None)
        user_id = getattr(session, "user_id", None)
        summaries = (
            get_store().list_memory_summaries(str(user_id), limit=3)
            if user_id
            else []
        )
        state["prior_memory_summary"] = (
            "; ".join(summaries) if summaries else "No prior session history."
        )


refund_resolution_specialist = Agent(
    name="refund_resolution_specialist",
    description=(
        "Handles refund eligibility verification, damaged/defective item claims, "
        "HITL-gated refund issuance, warranty exceptions, and priority ticket "
        "escalations."
    ),
    model=build_routed_model("pro"),
    generate_content_config=build_generation_config("pro"),
    instruction=REFUND_SPECIALIST_INSTRUCTION,
    tools=[
        lookup_order_details,
        search_return_policy,
        verify_refund_eligibility,
        issue_customer_refund_tool,
        escalate_critical_ticket,
    ],
    before_agent_callback=initialize_session_state,
)


root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
    name="orderguard_coordinator",
    description=(
        "Frontline SynthStore customer support coordinator for order status "
        "lookups, return policy search, and routing refund/escalation cases."
    ),
    model=build_routed_model("flash"),
    generate_content_config=build_generation_config("flash"),
    instruction=COORDINATOR_INSTRUCTION,
    sub_agents=[refund_resolution_specialist],
    tools=[
        lookup_order_details,
        search_return_policy,
        PreloadMemoryTool(),
    ],
    before_agent_callback=initialize_session_state,
    after_agent_callback=schedule_async_memory_consolidation,
)


app = App(
    root_agent=root_agent,
    name="app",
    plugins=[
        PolicyGuardrailPlugin(),
        ObservabilityPlugin(),
    ],
    events_compaction_config=build_compaction_config(),
    context_cache_config=build_context_cache_config(),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
