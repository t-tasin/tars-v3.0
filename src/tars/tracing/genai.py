"""Spans for model calls, named after the OpenTelemetry GenAI semantic conventions.

This is the only module that spells `gen_ai.` attribute names, so a convention change is
a change here. Prompts and completions are redacted before they are written to a span.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer

from tars.core.errors import describe_error
from tars.core.redaction import redact_json_text, redact_obj, redact_text

Operation = Literal["chat", "embeddings", "rerank"]

INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
CACHE_WRITE_TOKENS = "gen_ai.usage.cache_creation.input_tokens"


@contextmanager
def _model_span(
    tracer: Tracer,
    operation: Operation,
    provider: str,
    model: str,
    purpose: str,
    run_id: UUID | None,
) -> Iterator[Span]:
    attributes: dict[str, str] = {
        "gen_ai.operation.name": operation,
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        "tars.purpose": purpose,
    }
    if run_id is not None:
        attributes["tars.run_id"] = str(run_id)
    with tracer.start_as_current_span(
        f"{operation} {model}",
        kind=SpanKind.CLIENT,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as exc:
            # The exception message may carry private text; the class name is enough.
            span.set_status(Status(StatusCode.ERROR, describe_error(exc)))
            raise


def start_model_span(
    tracer: Tracer,
    *,
    operation: Operation,
    provider: str,
    model: str,
    purpose: str,
    run_id: UUID | None,
) -> AbstractContextManager[Span]:
    """A client span for one model call, current for the duration of the `with` block."""
    return _model_span(tracer, operation, provider, model, purpose, run_id)


def set_usage(
    span: Span,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> None:
    span.set_attribute(INPUT_TOKENS, input_tokens)
    span.set_attribute(OUTPUT_TOKENS, output_tokens)
    if cache_read_tokens:
        span.set_attribute(CACHE_READ_TOKENS, cache_read_tokens)
    if cache_write_tokens:
        span.set_attribute(CACHE_WRITE_TOKENS, cache_write_tokens)


def set_cost(span: Span, *, usd: Decimal, price_tier: str) -> None:
    """The cost of the call and the price tier that priced it (exact decimal text)."""
    span.set_attribute("tars.cost_usd", str(usd))
    span.set_attribute("tars.price_tier", price_tier)


def _dump(value: Any) -> str:
    """Redact the structure, serialise it, then redact the serialised string too."""
    return redact_json_text(json.dumps(redact_obj(value), default=str, ensure_ascii=False))


def record_prompt(span: Span, messages: list[dict]) -> None:
    """Attach the prompt messages, redacted, as a JSON string."""
    span.set_attribute("gen_ai.input.messages", _dump(messages))


def record_completion(span: Span, text: str) -> None:
    """Attach the model's reply, redacted, as a JSON string."""
    message = [{"role": "assistant", "parts": [{"type": "text", "content": redact_text(text)}]}]
    span.set_attribute("gen_ai.output.messages", _dump(message))
