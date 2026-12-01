"""Structured logging.

One `configure_logging()` call at process start wires structlog and the stdlib root logger.
Everything else does `log = get_logger(__name__)` and logs with key-value pairs:

    log.info("job.dispatched", job_id=str(job.id), purpose=job.purpose)

Development renders a console view; production (`json=True`) renders one JSON object per
line. Secrets must never be logged: log identifiers and counts, not payloads. As a last line
of defence every string in a log event is redacted before it is rendered.
"""

from __future__ import annotations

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


class _RedactingFormatter(structlog.stdlib.ProcessorFormatter):
    """Renders a record through the processor chain, then redacts the finished line."""

    def __init__(self, *, json_output: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._json = json_output

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        return redact_json_text(line) if self._json else redact_text(line)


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

    handler = logging.StreamHandler(sys.stderr)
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
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(log_level)

    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound logger, configuring with defaults if not yet configured."""
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)
