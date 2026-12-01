import io
import json
import logging
import sys

import structlog

from tars.core.logging import configure_logging, get_logger

SECRET = "sk" + "-ant-" + "api03-" + "FAKE" * 3
ADDRESS = "jane.doe@example.com"


def _rendered(*, json_output: bool, emit) -> str:
    """What the real configuration writes to stderr while `emit` logs."""
    original, buffer = sys.stderr, io.StringIO()
    try:
        sys.stderr = buffer
        configure_logging(json=json_output, cache_loggers=False)
        emit(get_logger("test"))
    finally:
        sys.stderr = original
        configure_logging(cache_loggers=False)  # the tests' own configuration
    return buffer.getvalue()


def test_the_real_configuration_keeps_logger_caching_on():
    try:
        configure_logging()
        assert structlog.get_config()["cache_logger_on_first_use"] is True
    finally:
        configure_logging(cache_loggers=False)  # the tests' own configuration


def test_a_secret_in_a_log_field_or_message_is_not_rendered():
    out = _rendered(
        json_output=True,
        emit=lambda log: log.info(f"saw {SECRET}", note=ADDRESS, nested={"k": [SECRET]}),
    )

    assert SECRET not in out and ADDRESS not in out
    record = json.loads(out)
    assert record["event"] == "saw [REDACTED:anthropic_key]"
    assert record["note"] == "[REDACTED:email]"


def test_a_secret_in_the_console_rendering_is_not_shown():
    out = _rendered(json_output=False, emit=lambda log: log.info("x", note=SECRET))

    assert SECRET not in out and "[REDACTED:anthropic_key]" in out


def test_a_secret_in_a_logged_exception_is_not_rendered():
    def emit(log):
        try:
            raise ValueError(f"bad {SECRET}")
        except ValueError:
            log.exception("failed")

    out = _rendered(json_output=True, emit=emit)

    assert SECRET not in out and "ValueError" in out


def test_non_text_values_are_logged_unchanged():
    out = _rendered(json_output=True, emit=lambda log: log.info("n", count=3, ok=True))

    record = json.loads(out)
    assert record["count"] == 3 and record["ok"] is True


def test_a_standard_library_record_with_a_secret_is_not_rendered():
    def emit(_log):
        logging.getLogger("lib.thing").error("failed with %s for %s", SECRET, ADDRESS)

    out = _rendered(json_output=True, emit=emit)

    assert SECRET not in out and ADDRESS not in out
    assert "[REDACTED:anthropic_key]" in out


def test_a_standard_library_exception_message_is_not_rendered():
    def emit(_log):
        try:
            raise RuntimeError(f"job blew up: {SECRET}")
        except RuntimeError:
            logging.getLogger("apscheduler.executors").exception("Job raised an exception")

    out = _rendered(json_output=False, emit=emit)

    assert SECRET not in out and "RuntimeError" in out


def test_a_non_string_value_whose_repr_carries_a_secret_is_not_rendered():
    class Holder:
        def __repr__(self) -> str:
            return f"Holder({SECRET})"

    for json_output in (True, False):
        out = _rendered(json_output=json_output, emit=lambda log: log.info("x", obj=Holder()))
        assert SECRET not in out


def test_standard_library_and_structlog_records_share_one_line_format():
    def emit(log):
        log.info("native", a=1)
        logging.getLogger("lib").warning("foreign")

    lines = _rendered(json_output=True, emit=emit).splitlines()

    records = [json.loads(line) for line in lines]
    assert [r["event"] for r in records] == ["native", "foreign"]
    assert all("level" in r and "timestamp" in r for r in records)


def _stderr_of(emit) -> str:
    original, buffer = sys.stderr, io.StringIO()
    try:
        sys.stderr = buffer
        configure_logging(json=False, cache_loggers=False)
        emit(get_logger("test"))
    finally:
        sys.stderr = original
        configure_logging(cache_loggers=False)
    return buffer.getvalue()


def test_a_record_with_the_wrong_number_of_arguments_is_not_printed_raw():
    out = _stderr_of(lambda _log: logging.getLogger("lib").error("bad args %s %s", SECRET))

    assert SECRET not in out
    assert "log.format_failed" in out and "TypeError" in out and "lib" in out


def test_an_event_that_breaks_redaction_is_not_printed_raw():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Frozen:
        note: str

    out = _stderr_of(lambda log: log.info("x", s=frozenset({Frozen(SECRET)}), note=SECRET))

    assert SECRET not in out


def test_an_object_whose_repr_and_str_raise_does_not_break_logging():
    class Bad:
        def __repr__(self) -> str:
            raise RuntimeError(SECRET)

    out = _stderr_of(lambda log: log.info("after", obj=Bad(), note=SECRET))

    assert SECRET not in out and "after" in out


def test_the_handler_reports_a_failure_without_the_record():
    handler = logging.getLogger().handlers[0]
    record = logging.LogRecord("lib", logging.ERROR, __file__, 1, "secret %s", (SECRET,), None)
    original, buffer = sys.stderr, io.StringIO()
    try:
        sys.stderr = buffer
        try:
            raise OSError("disk")
        except OSError:
            handler.handleError(record)
    finally:
        sys.stderr = original

    assert SECRET not in buffer.getvalue() and "log.format_failed" in buffer.getvalue()
    assert "OSError" in buffer.getvalue()


def test_a_raising_formatter_never_reaches_the_default_error_printer(monkeypatch):
    from tars.core import redaction

    def boom(_obj):
        raise RuntimeError(SECRET)

    monkeypatch.setattr("tars.core.logging.redact_obj", boom)
    out = _stderr_of(lambda log: log.info("hello", note=SECRET))

    assert SECRET not in out and "log.format_failed" in out
    assert redaction  # imported only to show the module under test is the real one


def test_token_counts_in_a_log_line_are_kept_and_token_secrets_are_not():
    out = _rendered(
        json_output=True,
        emit=lambda log: log.info(
            "llm.done",
            prompt_tokens=12,
            completion_tokens=5,
            num_tokens=3,
            input_tokens=4,
            access_tokens="abc123",
            password=1234,
        ),
    )

    record = json.loads(out)
    assert [record[k] for k in ("prompt_tokens", "completion_tokens", "num_tokens")] == [12, 5, 3]
    assert record["input_tokens"] == 4
    assert (
        record["access_tokens"] == "[REDACTED:secret]" and record["password"] == "[REDACTED:secret]"
    )


def test_handle_error_falls_back_to_a_constant_when_the_failure_line_cannot_be_built(monkeypatch):
    import tars.core.logging as module

    def broken(*_args, **_kwargs):
        raise RuntimeError(SECRET)

    handler = next(h for h in logging.getLogger().handlers if hasattr(h, "_json"))
    record = logging.LogRecord("lib", logging.ERROR, __file__, 1, "x %s", (SECRET,), None)
    monkeypatch.setattr(module, "_failure_line", broken)
    original, buffer = sys.stderr, io.StringIO()
    try:
        sys.stderr = buffer
        handler.handleError(record)  # must not raise
    finally:
        sys.stderr = original

    assert buffer.getvalue().strip() == "log.format_failed"
