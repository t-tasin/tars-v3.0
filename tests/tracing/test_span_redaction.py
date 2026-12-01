import json

from tars.tracing.genai import record_completion, record_prompt, start_model_span

# Assembled at runtime so no source line looks like a real credential.
KEY = "sk" + "-ant-" + "api03-" + "FAKE"
EMAIL = "jane.doe@example.com"


def test_planted_personal_data_absent_from_exported_spans(tracer, in_memory_exporter):  # OBS-03
    with start_model_span(
        tracer, operation="chat", provider="fake", model="m", purpose="p", run_id=None
    ) as span:
        record_prompt(span, [{"role": "user", "content": f"{EMAIL} {KEY}"}])
        record_completion(span, "reply to +1 415 555 0100")

    dump = json.dumps([json.loads(s.to_json()) for s in in_memory_exporter.get_finished_spans()])
    for needle in [EMAIL, KEY, "415 555 0100"]:
        assert needle not in dump
    assert "[REDACTED:email]" in dump


def test_nested_message_content_is_redacted_too(tracer, in_memory_exporter):  # OBS-03
    messages = [{"role": "user", "content": [{"type": "text", "text": f"write to {EMAIL}"}]}]
    with start_model_span(
        tracer, operation="chat", provider="p", model="m", purpose="x", run_id=None
    ) as span:
        record_prompt(span, messages)

    assert EMAIL not in json.dumps([s.to_json() for s in in_memory_exporter.get_finished_spans()])
    assert messages[0]["content"][0]["text"] == f"write to {EMAIL}"  # caller's data unchanged
