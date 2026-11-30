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

"""Process-wide ADK session, artifact, and memory services shared across surfaces.

Registered under ``shared://`` so ADK web routes, A2A JSON-RPC, and the
FastAPI runner share one persistent session backend:
- Cloud SQL PostgreSQL (``postgresql+asyncpg://``) in Cloud Run, loading the
  database password from Secret Manager / env injection.
- Persistent local SQLite (``sqlite+aiosqlite://``) by default in local dev.
- ``InMemorySessionService`` when ``USE_IN_MEMORY_SESSION=true`` or
  ``INTEGRATION_TEST=TRUE``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.cli.utils.service_factory import create_session_service_from_options
from google.adk.memory import InMemoryMemoryService

from app.secrets import get_secret

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"

_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


@functools.cache
def get_session_service():
    """Process-wide persistent session service shared across every serving surface."""
    from urllib.parse import quote

    if (
        os.environ.get("USE_IN_MEMORY_SESSION", "").strip().lower() == "true"
        or os.environ.get("INTEGRATION_TEST", "").strip().lower() == "true"
    ):
        from google.adk.sessions.in_memory_session_service import (
            InMemorySessionService,
        )

        return InMemorySessionService()

    db_user = os.environ.get("DB_USER", "postgres")
    db_name = os.environ.get("DB_NAME", "postgres")
    db_pass = os.environ.get("DB_PASS") or get_secret("orderguard-agent-db-password")
    instance_connection_name = os.environ.get("INSTANCE_CONNECTION_NAME")

    if instance_connection_name and db_pass:
        # URL-encode credentials/instance; '[' would otherwise trigger IPv6 parsing.
        encoded_user = quote(db_user, safe="")
        encoded_pass = quote(db_pass, safe="")
        encoded_instance = instance_connection_name.replace(":", "%3A")
        session_service_uri = (
            f"postgresql+asyncpg://{encoded_user}:{encoded_pass}@"
            f"/{db_name}?host=/cloudsql/{encoded_instance}"
        )
        return create_session_service_from_options(
            base_dir=_AGENT_DIR, session_service_uri=session_service_uri
        )

    session_db_path = Path(
        os.environ.get(
            "ORDERGUARD_SESSION_DB_PATH",
            str(Path(_AGENT_DIR) / "data" / "sessions.db"),
        )
    )
    session_db_path.parent.mkdir(parents=True, exist_ok=True)
    sqlite_uri = f"sqlite+aiosqlite:///{session_db_path}"
    return create_session_service_from_options(
        base_dir=_AGENT_DIR, session_service_uri=sqlite_uri
    )


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


@functools.cache
def get_memory_service():
    """Process-wide memory service: Vertex AI Memory Bank when configured, else in-memory."""
    engine_id = os.environ.get("MEMORY_BANK_AGENT_ENGINE_ID", "").strip()
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("MEMORY_BANK_LOCATION", "us-central1").strip()
    if engine_id and project_id:
        from google.adk.memory import VertexAiMemoryBankService

        return VertexAiMemoryBankService(
            project=project_id,
            location=location,
            agent_engine_id=engine_id,
        )
    return InMemoryMemoryService()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())
