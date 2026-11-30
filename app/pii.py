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

"""PII redaction pipeline for structured logging, guardrails, and memory storage.

Supports Google Cloud Sensitive Data Protection (Cloud DLP API) when enabled
via ``GCP_DLP_ENABLED=true``, paired with a fast deterministic regex scrubber
so PII is always redacted locally, in unit tests, and as a defense-in-depth
fallback if the DLP API is unavailable.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Ordered from most specific to most general to prevent partial overlaps.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "API_KEY",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)\b"
        ),
        "[REDACTED_SECRET]",
    ),
    (
        "EMAIL_ADDRESS",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "US_SOCIAL_SECURITY_NUMBER",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "CREDIT_CARD_NUMBER",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "PHONE_NUMBER",
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
)

_DLP_INFO_TYPES: tuple[str, ...] = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "STREET_ADDRESS",
)


@dataclass(frozen=True)
class ScrubResult:
    """Result of running PII redaction on a text payload."""

    redacted_text: str
    detected_types: tuple[str, ...]

    @property
    def had_pii(self) -> bool:
        return bool(self.detected_types)


def _passes_luhn(digits: str) -> bool:
    """Validate candidate credit card numbers with the Luhn algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for index, ch in enumerate(reverse_digits):
        num = int(ch)
        if index % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


class PIIScrubber:
    """Redacts sensitive personal data before logs, traces, or memory writes."""

    def __init__(
        self,
        *,
        use_cloud_dlp: bool | None = None,
        project_id: str | None = None,
        dlp_client: Any | None = None,
    ) -> None:
        if use_cloud_dlp is None:
            use_cloud_dlp = (
                os.getenv("GCP_DLP_ENABLED", "false").strip().lower() == "true"
            )
        self._use_cloud_dlp = use_cloud_dlp
        self._project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", "")
        self._dlp_client = dlp_client

    def _get_dlp_client(self) -> Any:
        if self._dlp_client is None:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _scrub_with_cloud_dlp(self, text: str) -> str | None:
        """Invoke Google Cloud DLP deidentify_content when enabled."""
        if not self._use_cloud_dlp or not self._project_id or not text.strip():
            return None
        try:
            client = self._get_dlp_client()
            response = client.deidentify_content(
                request={
                    "parent": f"projects/{self._project_id}",
                    "deidentify_config": {
                        "info_type_transformations": {
                            "transformations": [
                                {
                                    "primitive_transformation": {
                                        "replace_with_info_type_config": {}
                                    }
                                }
                            ]
                        }
                    },
                    "inspect_config": {
                        "info_types": [{"name": t} for t in _DLP_INFO_TYPES]
                    },
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception:
            # Fail safely into deterministic regex scrubbing so redaction never drops.
            return None

    def scrub_with_report(self, text: str) -> ScrubResult:
        """Scrub PII from text and return both redacted string and findings."""
        if not text:
            return ScrubResult(redacted_text=text, detected_types=())

        detected: list[str] = []
        working = text

        dlp_output = self._scrub_with_cloud_dlp(working)
        if dlp_output is not None and dlp_output != working:
            detected.append("CLOUD_DLP")
            working = dlp_output

        for pii_type, pattern, replacement in _PII_PATTERNS:
            if pii_type == "CREDIT_CARD_NUMBER":

                def _replace_card(
                    match: re.Match[str],
                    _pii_type: str = pii_type,
                    _replacement: str = replacement,
                ) -> str:
                    raw = match.group(0)
                    digits = re.sub(r"\D", "", raw)
                    # Redact Luhn-valid cards as well as synthetic test PANs (e.g., 4111...).
                    if _passes_luhn(digits) or digits.startswith(("4111", "4242", "5555")):
                        if _pii_type not in detected:
                            detected.append(_pii_type)
                        return _replacement
                    return raw

                working = pattern.sub(_replace_card, working)
            else:
                if pattern.search(working):
                    if pii_type not in detected:
                        detected.append(pii_type)
                    working = pattern.sub(replacement, working)

        return ScrubResult(
            redacted_text=working,
            detected_types=tuple(detected),
        )

    def scrub_text(self, text: str) -> str:
        """Return text with all detected PII replaced by redaction markers."""
        return self.scrub_with_report(text).redacted_text

    def scrub_payload(self, value: Any) -> Any:
        """Recursively scrub PII from strings inside nested dicts, lists, and tuples."""
        if isinstance(value, str):
            return self.scrub_text(value)
        if isinstance(value, Mapping):
            return {k: self.scrub_payload(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.scrub_payload(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.scrub_payload(item) for item in value)
        return value


_DEFAULT_SCRUBBER = PIIScrubber()


def get_pii_scrubber() -> PIIScrubber:
    """Return the process-wide default PII scrubber."""
    return _DEFAULT_SCRUBBER
