import io
import json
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
