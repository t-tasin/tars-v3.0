"""Structured logging.

One `configure_logging()` call at process start wires structlog and the stdlib root logger.
Everything else does `log = get_logger(__name__)` and logs with key-value pairs:

    log.info("job.dispatched", job_id=str(job.id), purpose=job.purpose)

Development renders a console view; production (`json=True`) renders one JSON object per
line. Secrets must never be logged: log identifiers and counts, not payloads. As a last line
of defence every string in a log event is redacted before it is rendered.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
from typing import Any

import structlog

from tars.core.redaction import redact_json_text, redact_obj, redact_text

_configured = False


def redact_log_event(
    _logger: object, _method: str, event_dict: structlog.types.EventDict
) -> structlog.types.EventDict:
    """Structlog processor: redact every string in the event, including the message."""
    return redact_obj(event_dict)


_format_failures = 0


def _failure_line(name: str, level: str, error: str, *, json_output: bool) -> str:
    """The only thing written when a record cannot be rendered: no message, args or fields."""
    global _format_failures
    _format_failures += 1
    fields = {
        "event": "log.format_failed",
        "logger": name,
        "level": level,
        "error": error,
        "count": _format_failures,
    }
    if json_output:
        return json.dumps(fields)
    details = " ".join(f"{k}={v}" for k, v in fields.items() if k != "event")
    return f"log.format_failed {details}"


class _RedactingFormatter(structlog.stdlib.ProcessorFormatter):
    """Renders a record through the processor chain, then redacts the finished line.

    It never raises and never lets a record through unrendered: any failure yields the
    fixed `log.format_failed` line, naming only the logger, level and error class.
    """

    def __init__(self, *, json_output: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._json = json_output

    def format(self, record: logging.LogRecord) -> str:
        try:
            line = super().format(record)
            return redact_json_text(line) if self._json else redact_text(line)
        except Exception as exc:
            return _failure_line(
                str(record.name), str(record.levelname), type(exc).__name__, json_output=self._json
            )


class _SafeHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """A stream handler whose error path prints a fixed line, never the record."""

    def __init__(self, stream: Any, *, json_output: bool) -> None:
        super().__init__(stream)
        self._json = json_output

    def handleError(self, record: logging.LogRecord) -> None:
        try:
            error = sys.exc_info()[1]
            line = _failure_line(
                str(getattr(record, "name", "")),
                str(getattr(record, "levelname", "")),
                type(error).__name__,
                json_output=self._json,
            )
        except Exception:  # even building the line failed: a constant, never the record
            line = "log.format_failed"
        with contextlib.suppress(Exception):  # nowhere left to report to
            sys.stderr.write(line + "\n")


def _copy_exc_info(
    _logger: object, _method: str, event_dict: structlog.types.EventDict
) -> structlog.types.EventDict:
    """For records from the standard library: carry the record's exception to the renderer."""
    record = event_dict.get("_record")
    if record is not None and record.exc_info and "exc_info" not in event_dict:
        event_dict["exc_info"] = record.exc_info
    return event_dict


def configure_logging(
    *, level: str = "INFO", json: bool = False, cache_loggers: bool = True
) -> None:
    """Configure structlog and stdlib logging. Idempotent.

    Both kinds of record (structlog's own, and the standard library's, which is what
    SQLAlchemy, APScheduler and asyncio use) end up in one handler on the root logger and
    take one path: the shared processors, redaction of every string in the event, the
    renderer, and finally redaction of the rendered line. What this covers: secret-shaped
    text in messages, fields, argument lists and exception text. What it does not: text
    no rule recognises (see `tars.core.redaction`).

    `cache_loggers` keeps each logger bound after first use (faster). Tests that swap the
    processors to capture output configure with it off, since a cached logger ignores later
    reconfiguration.
    """
    global _configured

    log_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=cache_loggers,
    )

    handler = _SafeHandler(sys.stderr, json_output=json)
    handler.setFormatter(
        _RedactingFormatter(
            json_output=json,
            foreign_pre_chain=[*shared_processors, _copy_exc_info],
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.format_exc_info,
                redact_log_event,  # after exception formatting, so tracebacks are covered
                renderer,
            ],
        )
    )
    logging.raiseExceptions = False  # nothing may print a record's text on a logging error
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(log_level)

    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound logger, configuring with defaults if not yet configured."""
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)
