"""Tracer provider construction. Exporting is off unless an endpoint is given."""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import ProxyTracerProvider


def setup_tracing(service_name: str, otlp_endpoint: str | None) -> TracerProvider:
    """Build the provider for a service and install it as the process-wide provider.

    With an endpoint, finished spans are sent there over OTLP/gRPC in batches (plain gRPC
    for `http://` or a bare host:port, TLS for `https://`). With none, spans are created and
    carry trace ids but go nowhere. The first provider installed wins; a later call returns
    its own provider without replacing the process-wide one.
    """
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if otlp_endpoint:
        insecure = not otlp_endpoint.startswith("https://")
        exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=insecure)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    if isinstance(trace.get_tracer_provider(), ProxyTracerProvider):
        trace.set_tracer_provider(provider)
    return provider
