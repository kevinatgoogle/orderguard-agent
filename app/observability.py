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

"""Structured JSON logging and OpenTelemetry distributed tracing setup.

Every log record emitted via ``get_logger`` passes through:
1. OpenTelemetry trace/span context injection (``trace_id``, ``span_id``).
2. Active PII redaction via ``PIIScrubber`` so raw sensitive data never reaches
   stdout, Cloud Logging, or downstream sinks.
3. ``structlog.processors.JSONRenderer`` for machine-parseable JSON logs.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from app.pii import get_pii_scrubber

_CONFIGURED = False


def _inject_otel_trace_context(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Attach active OpenTelemetry trace_id and span_id to every JSON log."""
    span = trace.get_current_span()
    span_ctx = span.get_span_context() if span is not None else None
    if span_ctx is not None and span_ctx.is_valid:
        event_dict["trace_id"] = format(span_ctx.trace_id, "032x")
        event_dict["span_id"] = format(span_ctx.span_id, "016x")
    return event_dict


def _redact_pii_processor(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Scrub PII from all string values in the structured log event."""
    scrubber = get_pii_scrubber()
    for key in list(event_dict.keys()):
        event_dict[key] = scrubber.scrub_payload(event_dict[key])
    return event_dict


def init_local_tracing(service_name: str = "orderguard-agent") -> TracerProvider:
    """Register a local OTel TracerProvider when not served via ADK otel_to_cloud."""
    current_provider = trace.get_tracer_provider()
    if isinstance(current_provider, TracerProvider):
        return current_provider
    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name})
    )
    trace.set_tracer_provider(provider)
    return provider


def configure_observability(
    *,
    log_level: int = logging.INFO,
) -> None:
    """Configure structured JSON logging with OTel trace context and PII scrubbing.

    Does not eagerly override the global OpenTelemetry ``TracerProvider`` at
    import time so ADK's ``get_fast_api_app(otel_to_cloud=True)`` can install
    the Google Cloud Trace exporter without conflict.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _inject_otel_trace_context,
            _redact_pii_processor,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )
    _CONFIGURED = True


def get_logger(component: str) -> structlog.BoundLogger:
    """Return a structured JSON logger bound to ``component``."""
    configure_observability()
    return structlog.get_logger().bind(component=component)


def get_tracer(instrumentation_name: str = "orderguard") -> trace.Tracer:
    """Return an OpenTelemetry tracer for creating distributed spans."""
    configure_observability()
    return trace.get_tracer(instrumentation_name)
