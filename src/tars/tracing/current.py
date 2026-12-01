"""The trace id of whatever is running now."""

from __future__ import annotations

from uuid import uuid4

from opentelemetry import trace


def current_trace_id() -> str:
    """32 lowercase hex characters: the active span's trace id, or a fresh one if no span
    is active (so an event published outside any span still carries a well-formed id).
    """
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        return format(context.trace_id, "032x")
    return uuid4().hex
