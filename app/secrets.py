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

"""Secure secret management backed by Google Cloud Secret Manager.

Provides a backend-agnostic ``SecretStore`` protocol so production deployments
fetch credentials from Google Cloud Secret Manager with a short TTL cache,
while local development and unit tests seamlessly use environment injection
without ever hardcoding secrets in source code.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable


class SecretNotFoundError(KeyError):
    """Raised when a requested secret cannot be resolved."""


@runtime_checkable
class SecretStore(Protocol):
    """Protocol for retrieving runtime secrets without hardcoded credentials."""

    def get_secret(self, secret_id: str, version: str = "latest") -> str: ...
    def invalidate(self, secret_id: str | None = None) -> None: ...


class SecretManagerStore:
    """Google Cloud Secret Manager client wrapper with in-process TTL caching."""

    def __init__(
        self,
        *,
        project_id: str,
        client: Any | None = None,
        ttl_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not project_id:
            raise ValueError(
                "project_id is required when using SecretManagerStore."
            )
        self._project_id = project_id
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._cache: dict[tuple[str, str], tuple[float, str]] = {}

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import secretmanager

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def _resource_name(self, secret_id: str, version: str) -> str:
        return (
            f"projects/{self._project_id}/secrets/{secret_id}"
            f"/versions/{version}"
        )

    def get_secret(self, secret_id: str, version: str = "latest") -> str:
        """Fetch a secret version from GCP Secret Manager with TTL caching."""
        cache_key = (secret_id, version)
        now = self._clock()
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]

        from google.api_core.exceptions import NotFound

        try:
            response = self._get_client().access_secret_version(
                request={"name": self._resource_name(secret_id, version)}
            )
        except NotFound as exc:
            raise SecretNotFoundError(
                f"Secret '{secret_id}' (version '{version}') was not found in "
                f"project '{self._project_id}'."
            ) from exc

        value = response.payload.data.decode("utf-8")
        self._cache[cache_key] = (now + self._ttl_seconds, value)
        return value

    def invalidate(self, secret_id: str | None = None) -> None:
        """Evict cached secrets so rotated values are fetched on next read."""
        if secret_id is None:
            self._cache.clear()
            return
        for key in list(self._cache):
            if key[0] == secret_id:
                self._cache.pop(key, None)


class EnvSecretStore:
    """Environment-variable secret store for local development and tests."""

    def __init__(self, environ: dict[str, str] | None = None) -> None:
        self._environ = environ

    def _lookup_map(self) -> dict[str, str]:
        return self._environ if self._environ is not None else dict(os.environ)

    def get_secret(self, secret_id: str, version: str = "latest") -> str:
        """Resolve a secret from environment variables (supports dash->underscore)."""
        env = self._lookup_map()
        candidates = (
            secret_id,
            secret_id.upper().replace("-", "_"),
        )
        for key in candidates:
            if key in env and env[key] != "":
                return env[key]
        raise SecretNotFoundError(
            f"Secret '{secret_id}' is not configured in environment variables. "
            "Configure it via GCP Secret Manager or your local .env file."
        )

    def invalidate(self, secret_id: str | None = None) -> None:
        """No-op for direct environment lookups."""
        return None


_SECRET_STORE: SecretStore | None = None


def get_secret_store() -> SecretStore:
    """Return the process-wide SecretStore selected by environment configuration.

    Defaults to ``secretmanager`` when running in Cloud Run (``K_SERVICE`` set)
    or when ``ORDERGUARD_SECRET_BACKEND=secretmanager``; otherwise uses
    ``EnvSecretStore`` for credential-free local development and testing.
    """
    global _SECRET_STORE
    if _SECRET_STORE is not None:
        return _SECRET_STORE

    default_backend = "secretmanager" if os.getenv("K_SERVICE") else "env"
    backend = os.getenv("ORDERGUARD_SECRET_BACKEND", default_backend).strip().lower()

    if backend in ("secretmanager", "gcp"):
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "")
        _SECRET_STORE = SecretManagerStore(project_id=project_id)
    elif backend in ("env", "local"):
        _SECRET_STORE = EnvSecretStore()
    else:
        raise ValueError(
            f"Unsupported ORDERGUARD_SECRET_BACKEND={backend!r}. "
            "Expected 'secretmanager' or 'env'."
        )
    return _SECRET_STORE


def set_secret_store(store: SecretStore | None) -> None:
    """Override the process-wide SecretStore (used in tests and custom setups)."""
    global _SECRET_STORE
    _SECRET_STORE = store


def get_secret(
    secret_id: str,
    *,
    version: str = "latest",
    default: str | None = None,
) -> str | None:
    """Retrieve a runtime secret, returning ``default`` if absent."""
    try:
        return get_secret_store().get_secret(secret_id, version=version)
    except SecretNotFoundError:
        return default
