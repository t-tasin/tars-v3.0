"""Tracer provider construction. Exporting is off unless an endpoint is given."""

from __future__ import annotations

import logging

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import ProxyTracerProvider

from tars.tracing.redacting import RedactingSpanExporter

log = logging.getLogger(__name__)

_installed: TracerProvider | None = None


def _add_exporter(provider: TracerProvider, exporter: SpanExporter) -> None:
    """The only way an exporter reaches a provider: always behind redaction."""
    provider.add_span_processor(BatchSpanProcessor(RedactingSpanExporter(exporter)))


def setup_tracing(service_name: str, otlp_endpoint: str | None) -> TracerProvider:
    """Build the provider for a service and install it as the process-wide provider.

    With an endpoint, finished spans are redacted and sent there over OTLP/gRPC in batches
    (plain gRPC for `http://` or a bare host:port, TLS for `https://`). With none, spans
    are created and carry trace ids but go nowhere. Calling it again returns the provider
    already installed, without a second exporter. If other code had already installed a
    process-wide provider, that provider is returned and a warning says export was not
    configured here.
    """
    global _installed
    if _installed is not None:
        return _installed
    existing = trace.get_tracer_provider()
    if not isinstance(existing, ProxyTracerProvider):
        log.warning(
            "tracing.not_configured: a tracer provider was already installed by other code; "
            "export was not configured by this call"
        )
        return existing  # type: ignore[return-value]
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if otlp_endpoint:
        insecure = not otlp_endpoint.startswith("https://")
        _add_exporter(provider, OTLPSpanExporter(endpoint=otlp_endpoint, insecure=insecure))
    trace.set_tracer_provider(provider)
    _installed = provider
    return provider
