"""The trace id of whatever is running now."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

from opentelemetry import trace

# An id held for the duration of a scope when no tracer provider is installed, so that
# everything inside the scope shares one id. Context variables are per task.
_held: ContextVar[str | None] = ContextVar("tars_held_trace_id", default=None)


def current_trace_id() -> str:
    """32 lowercase hex characters: the active span's trace id if there is a valid one;
    otherwise the id held by the enclosing `ensure_trace_id` scope; otherwise a new id.
    """
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        return format(context.trace_id, "032x")
    return _held.get() or uuid4().hex


@contextmanager
def ensure_trace_id() -> Iterator[str]:
    """Make `current_trace_id()` stable inside the block and yield that id.

    With a valid active span nothing is held (the span's id already is stable). Otherwise
    the enclosing scope's id is reused, or a new one is held until the block ends.
    """
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        yield format(context.trace_id, "032x")
        return
    existing = _held.get()
    if existing is not None:
        yield existing
        return
    token = _held.set(uuid4().hex)
    try:
        yield current_trace_id()
    finally:
        _held.reset(token)
