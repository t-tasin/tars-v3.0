from uuid import uuid4

import pytest
from opentelemetry.trace import SpanKind

from tars.tracing.genai import record_completion, record_prompt, set_usage, start_model_span


def _only_span(exporter):
    [span] = exporter.get_finished_spans()
    return span


def test_model_span_carries_operation_provider_model_purpose_and_run(tracer, in_memory_exporter):
    run_id = uuid4()

    with start_model_span(
        tracer, operation="chat", provider="fake", model="m1", purpose="triage", run_id=run_id
    ):
        pass

    span = _only_span(in_memory_exporter)
    assert span.name == "chat m1"
    assert span.kind == SpanKind.CLIENT
    attrs = dict(span.attributes)
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.provider.name"] == "fake"
    assert attrs["gen_ai.request.model"] == "m1"
    assert attrs["tars.purpose"] == "triage"
    assert attrs["tars.run_id"] == str(run_id)


def test_model_span_without_a_run_has_no_run_attribute(tracer, in_memory_exporter):
    with start_model_span(
        tracer, operation="embeddings", provider="p", model="m", purpose="x", run_id=None
    ):
        pass

    assert "tars.run_id" not in _only_span(in_memory_exporter).attributes


def test_set_usage_records_plain_integers(tracer, in_memory_exporter):
    with start_model_span(
        tracer, operation="chat", provider="p", model="m", purpose="x", run_id=None
    ) as span:
        set_usage(span, input_tokens=10, output_tokens=5, cache_read_tokens=3, cache_write_tokens=2)

    attrs = dict(_only_span(in_memory_exporter).attributes)
    assert attrs["gen_ai.usage.input_tokens"] == 10
    assert attrs["gen_ai.usage.output_tokens"] == 5
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 3
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 2


def test_set_usage_leaves_out_cache_counts_that_are_zero(tracer, in_memory_exporter):
    with start_model_span(
        tracer, operation="chat", provider="p", model="m", purpose="x", run_id=None
    ) as span:
        set_usage(span, input_tokens=1, output_tokens=2)

    attrs = dict(_only_span(in_memory_exporter).attributes)
    assert "gen_ai.usage.cache_read.input_tokens" not in attrs
    assert "gen_ai.usage.cache_creation.input_tokens" not in attrs


def test_prompt_and_completion_are_recorded_as_json(tracer, in_memory_exporter):
    with start_model_span(
        tracer, operation="chat", provider="p", model="m", purpose="x", run_id=None
    ) as span:
        record_prompt(span, [{"role": "user", "content": "hello"}])
        record_completion(span, "hi there")

    attrs = dict(_only_span(in_memory_exporter).attributes)
    assert '"hello"' in attrs["gen_ai.input.messages"]
    assert '"hi there"' in attrs["gen_ai.output.messages"]


def test_an_exception_marks_the_span_failed_by_class_name_only(tracer, in_memory_exporter):
    with (
        pytest.raises(ValueError),
        start_model_span(
            tracer, operation="chat", provider="p", model="m", purpose="x", run_id=None
        ),
    ):
        raise ValueError("MARKER-in-message")

    span = _only_span(in_memory_exporter)
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "ValueError"
    assert "MARKER-in-message" not in span.to_json()
    assert span.events == ()
