import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Link, Status, StatusCode

from tars.tracing import redacting
from tars.tracing.redacting import PLACEHOLDER, RedactingSpanExporter

SECRET = "sk" + "-ant-" + "api03-" + "FAKE" * 3
ADDRESS = "jane.doe@example.com"
NEEDLES = ("FAKEFAKE", ADDRESS, "hunter2")


class _Inner(InMemorySpanExporter):
    def __init__(self):
        super().__init__()
        self.shutdowns = 0
        self.flushes = 0

    def shutdown(self) -> None:
        self.shutdowns += 1

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        self.flushes += 1
        return True


@pytest.fixture
def inner() -> _Inner:
    return _Inner()


@pytest.fixture
def exporter(inner):
    return RedactingSpanExporter(inner)


@pytest.fixture
def tracer(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield provider.get_tracer("tests")
    provider.shutdown()


def _everything(span) -> str:
    return span.to_json() + repr(span.name) + repr(dict(span.resource.attributes))


def test_an_arbitrary_attribute_is_redacted(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        span.set_attribute("x", f"saw {SECRET}")

    [out] = inner.get_finished_spans()
    assert dict(out.attributes)["x"] == "saw [REDACTED:anthropic_key]"


def test_a_secret_under_a_secret_key_name_is_replaced(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        span.set_attribute("http.request.header.authorization", "Basic abc")
        span.set_attribute("gen_ai.usage.input_tokens", 7)

    [out] = inner.get_finished_spans()
    attrs = dict(out.attributes)
    assert attrs["http.request.header.authorization"] == "[REDACTED:secret]"
    assert attrs["gen_ai.usage.input_tokens"] == 7


def test_event_names_and_attributes_are_redacted(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        span.add_event(f"event {ADDRESS}", {"k": SECRET, "n": 3})

    [out] = inner.get_finished_spans()
    [event] = out.events
    assert ADDRESS not in event.name and SECRET not in dict(event.attributes)["k"]
    assert dict(event.attributes)["n"] == 3


def test_a_recorded_exception_message_is_redacted(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        span.record_exception(ValueError(f"bad {SECRET}"))

    [out] = inner.get_finished_spans()
    assert not any(n in _everything(out) for n in NEEDLES)
    assert "ValueError" in _everything(out)


def test_the_span_name_is_redacted(tracer, inner):
    with tracer.start_as_current_span(f"call {ADDRESS}"):
        pass

    [out] = inner.get_finished_spans()
    assert out.name == "call [REDACTED:email]"


def test_a_sequence_attribute_is_redacted(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        span.set_attribute("list", [f"a {SECRET}", "b"])
        span.set_attribute("ints", [1, 2, 3])
        span.set_attribute("flags", [True, False])
        span.set_attribute("floats", [1.5])

    [out] = inner.get_finished_spans()
    attrs = dict(out.attributes)
    assert attrs["list"] == ("a [REDACTED:anthropic_key]", "b")
    assert attrs["ints"] == (1, 2, 3) and attrs["flags"] == (True, False)
    assert attrs["floats"] == (1.5,)


def test_a_status_description_is_redacted(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        span.set_status(Status(StatusCode.ERROR, f"failed {SECRET}"))

    [out] = inner.get_finished_spans()
    assert out.status.status_code == StatusCode.ERROR
    assert SECRET not in (out.status.description or "")


def test_link_attributes_are_redacted(tracer, inner):
    with tracer.start_as_current_span("other") as other:
        link_context = other.get_span_context()
    with tracer.start_as_current_span("s", links=[Link(link_context, {"who": ADDRESS})]):
        pass

    out = [s for s in inner.get_finished_spans() if s.name == "s"][0]
    assert dict(out.links[0].attributes)["who"] == "[REDACTED:email]"
    assert out.links[0].context.span_id == link_context.span_id


def test_resource_attributes_are_redacted(inner):
    from opentelemetry.sdk.resources import Resource

    exporter = RedactingSpanExporter(inner)
    provider = TracerProvider(resource=Resource.create({"owner": ADDRESS, "service.name": "svc"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("t").start_as_current_span("s"):
        pass
    provider.shutdown()

    [out] = inner.get_finished_spans()
    assert ADDRESS not in repr(dict(out.resource.attributes))
    assert out.resource.attributes["service.name"] == "svc"


def test_ids_and_timing_are_unchanged(tracer, inner):
    seen = []

    class Spy(InMemorySpanExporter):
        def export(self, spans):
            seen.extend(spans)
            return super().export(spans)

    spy = Spy()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spy))
    t = provider.get_tracer("t")
    with t.start_as_current_span("parent") as parent, t.start_as_current_span("child") as child:
        child.set_attribute("x", SECRET)
    original = {s.name: s for s in seen}

    redacted = RedactingSpanExporter(inner)
    assert redacted.export(seen) == SpanExportResult.SUCCESS
    for out in inner.get_finished_spans():
        src = original[out.name]
        assert out.context.trace_id == src.context.trace_id
        assert out.context.span_id == src.context.span_id
        assert out.context.trace_flags == src.context.trace_flags
        assert out.start_time == src.start_time and out.end_time == src.end_time
        assert out.kind == src.kind
        assert (out.parent.span_id if out.parent else None) == (
            src.parent.span_id if src.parent else None
        )
    assert parent.get_span_context().trace_id == child.get_span_context().trace_id
    provider.shutdown()


def test_a_redaction_error_on_one_span_does_not_leak_it_or_lose_the_others(inner, monkeypatch):
    real = redacting.redact_obj

    def failing(obj):
        if "poison" in repr(obj):
            raise RuntimeError("boom")
        return real(obj)

    monkeypatch.setattr(redacting, "redact_obj", failing)
    exporter = RedactingSpanExporter(inner)
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("good1") as span:
        span.set_attribute("a", f"x {ADDRESS}")
    with tracer.start_as_current_span("bad") as span:
        span.set_attribute("a", f"poison {SECRET}")
        span.set_attribute("n", 5)
    with tracer.start_as_current_span("good2") as span:
        span.set_attribute("a", "fine")
    provider.shutdown()

    spans = {s.name: s for s in inner.get_finished_spans()}
    assert set(spans) == {"good1", "good2", PLACEHOLDER}
    assert exporter.failures == 1
    dump = "".join(s.to_json() for s in spans.values())
    assert SECRET not in dump and ADDRESS not in dump and "poison" not in dump
    bad = [s for s in spans.values() if s.name not in ("good1", "good2")][0]
    assert set(dict(bad.attributes).values()) == {PLACEHOLDER}
    assert dict(spans["good2"].attributes)["a"] == "fine"


def test_an_inner_exporter_failure_is_reported_not_raised(tracer):
    class Broken(InMemorySpanExporter):
        def export(self, spans):
            raise OSError("down")

    exporter = RedactingSpanExporter(Broken())
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("t").start_as_current_span("s"):
        pass  # must not raise into the SDK
    assert exporter.export([]) == SpanExportResult.FAILURE
    provider.shutdown()


def test_shutdown_and_force_flush_are_forwarded(exporter, inner):
    assert exporter.force_flush(5) is True
    exporter.shutdown()
    assert inner.flushes == 1 and inner.shutdowns == 1


def test_redacting_many_spans_is_fast(tracer, inner):
    start = time.perf_counter()
    for i in range(300):
        with tracer.start_as_current_span(f"s{i}") as span:
            span.set_attribute("a", "plain text " * 20)
    assert time.perf_counter() - start < 10.0


def test_dropped_counts_and_scope_are_kept_on_the_redacted_span(inner):
    from opentelemetry.sdk.trace import SpanLimits

    provider = TracerProvider(span_limits=SpanLimits(max_attributes=1, max_events=1))
    provider.add_span_processor(SimpleSpanProcessor(RedactingSpanExporter(inner)))
    with provider.get_tracer("scope-name", "1.2").start_as_current_span("s") as span:
        span.set_attribute("a", 1)
        span.set_attribute("b", 2)
        span.add_event("e1")
        span.add_event("e2")
    provider.shutdown()

    [out] = inner.get_finished_spans()
    assert out.dropped_attributes == 1 and out.dropped_events == 1
    assert out.instrumentation_scope.name == "scope-name"


def test_the_placeholder_span_keeps_scope_and_service_name(inner, monkeypatch):
    from opentelemetry.sdk.resources import Resource

    def failing(_obj):
        raise RuntimeError("boom")

    monkeypatch.setattr(redacting, "redact_obj", failing)
    provider = TracerProvider(resource=Resource.create({"service.name": "svc", "x": ADDRESS}))
    provider.add_span_processor(SimpleSpanProcessor(RedactingSpanExporter(inner)))
    with provider.get_tracer("scope-name").start_as_current_span("s") as span:
        span.set_attribute("a", SECRET)
    provider.shutdown()

    [out] = inner.get_finished_spans()
    assert out.name == PLACEHOLDER
    assert out.instrumentation_scope.name == "scope-name"
    assert out.resource.attributes["service.name"] == "svc"
    assert ADDRESS not in repr(dict(out.resource.attributes))


def test_usage_counts_survive_and_token_secrets_do_not(tracer, inner):
    with tracer.start_as_current_span("s") as span:
        for name, value in {
            "gen_ai.usage.input_tokens": 9,
            "gen_ai.usage.output_tokens": 8,
            "gen_ai.usage.cache_read.input_tokens": 7,
            "gen_ai.usage.cache_creation.input_tokens": 6,
            "prompt_tokens": 12,
            "completion_tokens": 5,
            "num_tokens": 3,
        }.items():
            span.set_attribute(name, value)
        span.set_attribute("access_tokens", "abc123")
        span.set_attribute("refresh_tokens", ["abc123"])
        span.set_attribute("password", 1234)

    [out] = inner.get_finished_spans()
    attrs = dict(out.attributes)
    assert [attrs[k] for k in ("prompt_tokens", "completion_tokens", "num_tokens")] == [12, 5, 3]
    assert attrs["gen_ai.usage.input_tokens"] == 9
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 6
    assert attrs["access_tokens"] == attrs["password"] == "[REDACTED:secret]"
    assert attrs["refresh_tokens"] == "[REDACTED:secret]"


def _scope_text(scope) -> str:
    return repr((scope.name, scope.version, scope.schema_url, dict(scope.attributes or {})))


def test_the_instrumentation_scope_is_redacted(inner):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(RedactingSpanExporter(inner)))
    tracer = provider.get_tracer(
        f"lib-{SECRET}",
        f"1.0-{ADDRESS}",
        schema_url=f"https://example.com/{SECRET}",
        attributes={"owner": ADDRESS, "plain": "kept", "n": 3},
    )
    with tracer.start_as_current_span("s"):
        pass
    provider.shutdown()

    [out] = inner.get_finished_spans()
    text = _scope_text(out.instrumentation_scope)
    assert not any(needle in text for needle in NEEDLES)
    assert out.instrumentation_scope.name == "lib-[REDACTED:anthropic_key]"
    assert dict(out.instrumentation_scope.attributes)["plain"] == "kept"
    assert dict(out.instrumentation_scope.attributes)["n"] == 3


def test_the_placeholder_span_scope_carries_no_secret(inner, monkeypatch):
    def failing(_obj):
        raise RuntimeError("boom")

    monkeypatch.setattr(redacting, "redact_obj", failing)
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(RedactingSpanExporter(inner)))
    tracer = provider.get_tracer(
        f"lib-{SECRET}",
        f"1.0-{ADDRESS}",
        schema_url=f"https://example.com/{SECRET}",
        attributes={"owner": ADDRESS},
    )
    with tracer.start_as_current_span("s"):
        pass
    provider.shutdown()

    [out] = inner.get_finished_spans()
    assert out.name == PLACEHOLDER
    text = _scope_text(out.instrumentation_scope)
    assert not any(needle in text for needle in NEEDLES)


def test_a_span_without_a_scope_keeps_none(inner):
    from opentelemetry.sdk.trace import ReadableSpan

    from tars.tracing.redacting import _placeholder_span, _redact_span

    span = ReadableSpan(name="s", instrumentation_scope=None)
    assert _redact_span(span).instrumentation_scope is None
    assert _placeholder_span(span).instrumentation_scope is None
