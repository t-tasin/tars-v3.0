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

import structlog

from tars.core.redaction import redact_obj

_configured = False


def redact_log_event(
    _logger: object, _method: str, event_dict: structlog.types.EventDict
) -> structlog.types.EventDict:
    """Structlog processor: redact every string in the event, including the message."""
    return redact_obj(event_dict)


def configure_logging(
    *, level: str = "INFO", json: bool = False, cache_loggers: bool = True
) -> None:
    """Configure structlog and stdlib logging. Idempotent.

    `cache_loggers` keeps each logger bound after first use (faster). Tests that swap the
    processors to capture output configure with it off, since a cached logger ignores later
    reconfiguration.
    """
    global _configured

    log_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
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
        processors=[
            *shared_processors,
            structlog.processors.format_exc_info,
            redact_log_event,  # after exception formatting, so tracebacks are covered
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=cache_loggers,
    )

    # Route stdlib logging (SQLAlchemy, APScheduler) through the same level.
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=log_level, force=True)

    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound logger, configuring with defaults if not yet configured."""
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)
