import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tars.tracing import current_trace_id, setup


class _RecordingExporter(InMemorySpanExporter):
    created: list[dict] = []

    def __init__(self, **kwargs):
        super().__init__()
        type(self).created.append(kwargs)

    def export(self, spans) -> SpanExportResult:
        return super().export(spans)


@pytest.fixture
def fake_exporter(monkeypatch):
    _RecordingExporter.created = []
    monkeypatch.setattr(setup, "OTLPSpanExporter", _RecordingExporter)
    return _RecordingExporter


def test_without_an_endpoint_no_exporter_is_created(fake_exporter):
    provider = setup.setup_tracing("svc", None)
    try:
        assert isinstance(provider, TracerProvider)
        assert fake_exporter.created == []
        assert provider.resource.attributes["service.name"] == "svc"
    finally:
        provider.shutdown()


def test_with_an_endpoint_an_exporter_is_created_for_it(fake_exporter):
    provider = setup.setup_tracing("svc", "http://127.0.0.1:4317")
    try:
        assert fake_exporter.created == [{"endpoint": "http://127.0.0.1:4317", "insecure": True}]
    finally:
        provider.shutdown()


def test_an_https_endpoint_is_not_insecure(fake_exporter):
    provider = setup.setup_tracing("svc", "https://collector.example.org:4317")
    try:
        assert fake_exporter.created[0]["insecure"] is False
    finally:
        provider.shutdown()


def test_current_trace_id_follows_the_active_span(tracer):
    with tracer.start_as_current_span("s") as span:
        assert current_trace_id() == format(span.get_span_context().trace_id, "032x")


def test_current_trace_id_generates_one_without_a_span():
    first, second = current_trace_id(), current_trace_id()
    assert len(first) == 32 and int(first, 16) >= 0
    assert first != second
