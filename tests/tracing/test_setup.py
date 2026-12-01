import re

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

from tars.tracing import current_trace_id, setup

SECRET = "sk" + "-ant-" + "api03-" + "FAKE" * 3


class _RecordingExporter(InMemorySpanExporter):
    created: list[dict] = []
    instances: list["_RecordingExporter"] = []

    def __init__(self, **kwargs):
        super().__init__()
        type(self).created.append(kwargs)
        type(self).instances.append(self)


@pytest.fixture(autouse=True)
def isolated_global_provider(monkeypatch):
    """Each test starts with no process-wide provider and restores the real state after."""
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
    monkeypatch.setattr(setup, "_installed", None)


@pytest.fixture
def fake_exporter(monkeypatch):
    _RecordingExporter.created = []
    _RecordingExporter.instances = []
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


def test_the_installed_exporter_is_always_wrapped_in_redaction(fake_exporter):
    provider = setup.setup_tracing("svc", "http://127.0.0.1:4317")
    try:
        with provider.get_tracer("t").start_as_current_span("s") as span:
            span.set_attribute("x", f"saw {SECRET}")
        provider.force_flush()
        [inner] = fake_exporter.instances
        [out] = inner.get_finished_spans()
        assert SECRET not in out.to_json()
    finally:
        provider.shutdown()


def test_the_first_call_installs_the_global_provider(fake_exporter):
    provider = setup.setup_tracing("svc", None)
    try:
        assert trace.get_tracer_provider() is provider
    finally:
        provider.shutdown()


def test_a_second_call_returns_the_installed_provider_without_a_second_exporter(fake_exporter):
    first = setup.setup_tracing("svc", "http://127.0.0.1:4317")
    try:
        second = setup.setup_tracing("other", "http://127.0.0.1:4318")
        assert second is first
        assert len(fake_exporter.created) == 1
    finally:
        first.shutdown()


def test_current_trace_id_follows_the_active_span(tracer):
    with tracer.start_as_current_span("s") as span:
        assert current_trace_id() == format(span.get_span_context().trace_id, "032x")


def test_current_trace_id_generates_one_without_a_span():
    first, second = current_trace_id(), current_trace_id()
    assert re.fullmatch(r"[0-9a-f]{32}", first) and re.fullmatch(r"[0-9a-f]{32}", second)
    assert first != second


def test_a_provider_installed_by_something_else_is_returned_with_one_warning(fake_exporter, caplog):
    other = TracerProvider()
    trace.set_tracer_provider(other)
    try:
        with caplog.at_level("WARNING"):
            provider = setup.setup_tracing("svc", "http://127.0.0.1:4317")
            again = setup.setup_tracing("svc", "http://127.0.0.1:4317")

        assert provider is other and again is other
        assert fake_exporter.created == []
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 2 and "not configured" in warnings[0].getMessage()
        assert setup._installed is None
    finally:
        other.shutdown()
