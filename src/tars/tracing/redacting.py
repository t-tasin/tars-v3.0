"""A span exporter that redacts every span before the real exporter sees it.

Whatever a span carries (name, attributes, event names and attributes, link attributes,
status description, resource attributes, instrumentation scope), including data added by
instrumentation this code base does not control, passes through redaction on its way out.
Trace ids, span ids, trace flags, parent, kind and timestamps are copied unchanged.

The wrapper never raises into the SDK. If redacting one span fails, that span is exported
with every text field replaced by a fixed placeholder and the failure is counted in
`failures`; it is never exported raw and it never costs the rest of the batch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Link, Status

from tars.core.redaction import redact_json_text, redact_obj, redact_text

PLACEHOLDER = "[REDACTED:error]"


def _attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    return redact_obj(dict(attributes or {}))


def _redact_scope(scope: InstrumentationScope | None) -> InstrumentationScope | None:
    """The scope with name, version, schema URL and attributes redacted; None stays None."""
    if scope is None:
        return None
    return InstrumentationScope(
        redact_text(scope.name),
        None if scope.version is None else redact_text(scope.version),
        None if scope.schema_url is None else redact_text(scope.schema_url),
        _attributes(scope.attributes),
    )


def _placeholder_scope(scope: InstrumentationScope | None) -> InstrumentationScope | None:
    """The scope for a span whose redaction failed: text redacted if that still works,
    else replaced; attributes replaced by placeholders. Never raises."""
    if scope is None:
        return None

    def text(value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return redact_text(value)
        except Exception:
            return PLACEHOLDER

    return InstrumentationScope(
        text(scope.name) or PLACEHOLDER,
        text(scope.version),
        text(scope.schema_url),
        {str(i): PLACEHOLDER for i, _ in enumerate(scope.attributes or {})},
    )


class _RedactedSpan(ReadableSpan):
    """A redacted copy that reports the original's dropped-item counts."""

    def __init__(self, original: ReadableSpan, **fields: Any) -> None:
        super().__init__(**fields)
        self._dropped = (
            original.dropped_attributes,
            original.dropped_events,
            original.dropped_links,
        )

    @property
    def dropped_attributes(self) -> int:
        return self._dropped[0]

    @property
    def dropped_events(self) -> int:
        return self._dropped[1]

    @property
    def dropped_links(self) -> int:
        return self._dropped[2]


def _redact_span(span: ReadableSpan) -> ReadableSpan:
    events = [
        Event(
            redact_text(event.name),
            _attributes(event.attributes),
            event.timestamp,
            limit=None,
        )
        for event in span.events
    ]
    links = [Link(link.context, _attributes(link.attributes)) for link in span.links]
    status = span.status
    description = None if status.description is None else redact_json_text(status.description)
    resource = Resource(_attributes(span.resource.attributes), span.resource.schema_url)
    return _RedactedSpan(
        span,
        name=redact_text(span.name),
        context=span.context,
        parent=span.parent,
        resource=resource,
        attributes=_attributes(span.attributes),
        events=events,
        links=links,
        kind=span.kind,
        status=Status(status.status_code, description),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=_redact_scope(span.instrumentation_scope),
    )


def _placeholder_span(span: ReadableSpan) -> ReadableSpan:
    """The span with every text and attribute value replaced; used when redaction failed."""

    def blank(attributes: Mapping[str, Any] | None) -> dict[str, str]:
        return {str(i): PLACEHOLDER for i, _ in enumerate(attributes or {})}

    status = span.status
    service = span.resource.attributes.get("service.name")
    return _RedactedSpan(
        span,
        name=PLACEHOLDER,
        context=span.context,
        parent=span.parent,
        resource=Resource({"service.name": service} if isinstance(service, str) else {}),
        attributes=blank(span.attributes),
        events=[
            Event(PLACEHOLDER, blank(e.attributes), e.timestamp, limit=None) for e in span.events
        ],
        links=[Link(link.context, blank(link.attributes)) for link in span.links],
        kind=span.kind,
        status=Status(status.status_code, None if status.description is None else PLACEHOLDER),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=_placeholder_scope(span.instrumentation_scope),
    )


class RedactingSpanExporter(SpanExporter):
    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner
        self.failures = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        safe: list[ReadableSpan] = []
        for span in spans:
            try:
                safe.append(_redact_span(span))
            except Exception:
                self.failures += 1
                with suppress(Exception):  # if even this fails the span is dropped, never raw
                    safe.append(_placeholder_span(span))
        try:
            return self._inner.export(safe)
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)
