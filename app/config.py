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

"""Centralized runtime configuration and strategic model routing for OrderGuard.

Strategic model routing assigns:
- ``flash`` tier (fast, low-latency): frontline intake, order lookups, policy
  search, and context-compaction summarization.
- ``pro`` tier (deep reasoning): multi-step refund adjudication, warranty
  exception analysis, and high-stakes refund/escalation decisions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from google.adk.models import Gemini
from google.genai import types

ModelTier = Literal["flash", "pro"]

# Preserves the scaffolded Flash model default; overridable via environment.
DEFAULT_FLASH_MODEL = "gemini-3.8-flash"
DEFAULT_PRO_MODEL = "gemini-3.1-pro-preview"

# Domain policy and AgentOps operational constants.
HITL_REFUND_THRESHOLD_USD: float = float(
    os.getenv("ORDERGUARD_HITL_REFUND_THRESHOLD_USD", "100.0")
)
MAX_ABSOLUTE_REFUND_USD: float = float(
    os.getenv("ORDERGUARD_MAX_REFUND_USD", "5000.0")
)
COMPACTION_TOKEN_THRESHOLD: int = int(
    os.getenv("ORDERGUARD_COMPACTION_TOKEN_THRESHOLD", "16000")
)
COMPACTION_EVENT_RETENTION_SIZE: int = int(
    os.getenv("ORDERGUARD_COMPACTION_RETENTION_EVENTS", "6")
)
CONTEXT_CACHE_MIN_TOKENS: int = int(
    os.getenv("ORDERGUARD_CONTEXT_CACHE_MIN_TOKENS", "2048")
)
CONTEXT_CACHE_TTL_SECONDS: int = int(
    os.getenv("ORDERGUARD_CONTEXT_CACHE_TTL_SECONDS", "1800")
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "orderguard.db"


@dataclass(frozen=True)
class ModelRouteSpec:
    """Metadata describing a routed model tier."""

    tier: ModelTier
    model_id: str
    purpose: str
    temperature: float
    max_output_tokens: int


def get_model_route_table() -> dict[ModelTier, ModelRouteSpec]:
    """Return the active strategic model routing table."""
    flash_id = os.getenv("ORDERGUARD_FLASH_MODEL", DEFAULT_FLASH_MODEL)
    pro_id = os.getenv("ORDERGUARD_PRO_MODEL", DEFAULT_PRO_MODEL)
    return {
        "flash": ModelRouteSpec(
            tier="flash",
            model_id=flash_id,
            purpose=(
                "Low-latency intake triage, order status lookups, return policy "
                "retrieval, and conversation history compaction."
            ),
            temperature=0.1,
            max_output_tokens=1024,
        ),
        "pro": ModelRouteSpec(
            tier="pro",
            model_id=pro_id,
            purpose=(
                "Complex refund adjudication, multi-clause warranty reasoning, "
                "HITL approval gating, and critical ticket escalation."
            ),
            temperature=0.2,
            max_output_tokens=2048,
        ),
    }


def select_model_id(tier: ModelTier) -> str:
    """Resolve the model identifier for a given routing tier."""
    return get_model_route_table()[tier].model_id


def build_routed_model(tier: ModelTier) -> Gemini:
    """Build an ADK ``Gemini`` model configured for the requested tier."""
    spec = get_model_route_table()[tier]
    return Gemini(
        model=spec.model_id,
        retry_options=types.HttpRetryOptions(attempts=3),
    )


def build_generation_config(tier: ModelTier) -> types.GenerateContentConfig:
    """Return deterministic generation parameters tuned for a routing tier."""
    spec = get_model_route_table()[tier]
    return types.GenerateContentConfig(
        temperature=spec.temperature,
        max_output_tokens=spec.max_output_tokens,
    )


def get_db_path() -> Path:
    """Resolve the persistent SQLite database path for synthetic store data."""
    configured = os.getenv("ORDERGUARD_DB_PATH")
    if configured:
        return Path(configured)
    return DEFAULT_DB_PATH
