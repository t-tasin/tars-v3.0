"""Safe use of a caller's JSON schema and of the model output it describes.

A schema is caller input, and the model's output is model input: neither may make the
gateway fetch anything, run for long, or recurse without bound. This module

- refuses, before anything is reserved, a schema that is too large, too deep or has too many
  nodes, uses any keyword outside a fixed allow-list (which leaves out regular expressions),
  or refers to anything outside its own document;
- applies the schema with the gateway's own metered evaluator (`schema_eval`, Draft 2020-12
  semantics for the allowed keywords), whose work is counted as it is done and stops at a
  fixed budget, and which never formats the output or the schema;
- bounds the model's output (size and nesting) before it is parsed, and turns any failure of
  the checking itself into an ordinary schema failure.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from tars.gateway.errors import InvalidRequest
from tars.gateway.schema_eval import BUDGET_EXCEEDED, check_keyword_shapes, evaluate

MAX_SCHEMA_BYTES = 64 * 1024
MAX_SCHEMA_DEPTH = 32
MAX_SCHEMA_NODES = 2_000
MAX_OUTPUT_DEPTH = 64
MAX_ENUM_ENTRIES = 100
MAX_DATA_BYTES = 1024  # one `enum` entry or one `const`, serialised
MAX_REQUIRED_NAMES = 200
OUTPUT_BYTES_PER_TOKEN = 16
OUTPUT_BYTES_SLACK = 4096
# The evaluator's step budget for one output. Chosen by measurement: the costliest shapes
# found take at most about 0.46 microseconds a step, so a whole budget is at most about
# 0.14 s of evaluation (under 0.2 s with parsing a 2 MB output), while an ordinary answer
# of record lists costs about 0.4 steps a byte, so answers up to about 700 KB fit.
VALIDATION_BUDGET = 300_000
MAX_REPORTED_ERRORS = 5

# The only keywords a schema object may use, grouped by what their value is. Everything else
# is refused by name: that covers regular expressions (`pattern`, `patternProperties`, which
# can take exponential time on a crafted value), `format`, `propertyNames`, `uniqueItems`
# (quadratic in the array), `$ref` and `$defs` (a reference can expand a small schema
# exponentially, or reach into data the walk never inspects), `$id`, `$anchor`,
# `$dynamicRef`, `$vocabulary`, `dependencies`, `dependentSchemas`, `contentSchema`,
# `unevaluated*`, `additionalItems`, `definitions` and anything unknown.

SUBSCHEMA_KEYWORDS = frozenset(
    {"items", "additionalProperties", "contains", "not", "if", "then", "else"}
)
SUBSCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
SUBSCHEMA_MAP_KEYWORDS = frozenset({"properties"})  # the keys are names, not keywords
PLAIN_KEYWORDS = frozenset(
    {
        "type", "enum", "const", "required", "title", "description", "default", "examples",
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties",
        "$schema", "$comment",
    }
)  # fmt: skip
DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"


def _keyword_reason(key: Any) -> str:
    text = str(key)
    return "schema_keyword_" + (text if len(text) <= 40 and set(text) <= _KEY_CHARS else "?")


def _check_data_caps(key: str, value: Any) -> None:
    """The size caps of the data keywords."""
    if key == "enum" and isinstance(value, list):
        if len(value) > MAX_ENUM_ENTRIES:
            raise InvalidRequest("schema_enum_too_large")
        for entry in value:
            _check_data_size(entry)
    elif key == "const":
        _check_data_size(value)
    elif key == "required" and isinstance(value, list) and len(value) > MAX_REQUIRED_NAMES:
        raise InvalidRequest("schema_required_too_long")


def _check_data_size(value: Any) -> None:
    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > MAX_DATA_BYTES:
        raise InvalidRequest("schema_data_too_large")


def _walk(schema: Any) -> None:
    """Visit every subschema reachable through the allowed keywords, by an explicit stack,
    refusing any keyword not allowed and any value of the wrong shape, with the depth and
    node caps applied as it goes. Data values (`enum`, `const`...) are not walked."""
    stack: list[tuple[Any, int]] = [(schema, 1)]
    nodes = 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > MAX_SCHEMA_NODES:
            raise InvalidRequest("schema_too_many_nodes")
        if depth > MAX_SCHEMA_DEPTH:
            raise InvalidRequest("schema_too_deep")
        if isinstance(node, bool):
            continue
        if not isinstance(node, dict):
            raise InvalidRequest("schema_shape")
        check_keyword_shapes(node)
        for key, value in node.items():
            if key in SUBSCHEMA_KEYWORDS:
                stack.append((value, depth + 1))
            elif key in SUBSCHEMA_LIST_KEYWORDS:
                if not isinstance(value, list) or not value:
                    raise InvalidRequest("schema_shape")
                stack.extend((sub, depth + 1) for sub in value)
            elif key in SUBSCHEMA_MAP_KEYWORDS:
                if not isinstance(value, dict):
                    raise InvalidRequest("schema_shape")
                stack.extend((sub, depth + 1) for sub in value.values())
            elif key in PLAIN_KEYWORDS:
                _check_data_caps(key, value)
                if key == "$schema" and value != DRAFT_2020_12:
                    raise InvalidRequest("schema_draft_not_supported")
            else:
                raise InvalidRequest(_keyword_reason(key))


@dataclass(frozen=True)
class CompiledSchema:
    """A schema that passed every check above, ready to apply to outputs."""

    schema: dict[str, Any]


def build_validator(schema: dict[str, Any] | None) -> CompiledSchema | None:
    """The checked schema, or None for no schema. Raises `InvalidRequest` for anything unsafe
    or malformed; nothing else escapes."""
    if schema is None:
        return None
    try:
        _walk(schema)
        if len(json.dumps(schema, ensure_ascii=False).encode("utf-8")) > MAX_SCHEMA_BYTES:
            raise InvalidRequest("schema_too_large")
        return CompiledSchema(schema)
    except InvalidRequest:
        raise
    except Exception:  # a keyword of the wrong kind, RecursionError, MemoryError, odd values
        raise InvalidRequest("output_schema_invalid") from None


_SAFE_KEY = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
_KEY_CHARS = _SAFE_KEY | {"$"}


def _safe_path(path: Any) -> str:
    parts = []
    for part in path:
        text = str(part)
        # "*" stands for any additional property, whose name is never shown
        parts.append(text[:40] if text == "*" or set(text) <= _SAFE_KEY else "?")
    return "/" + "/".join(parts)


def _too_deep(text: str) -> bool:
    """Whether brackets in `text` nest deeper than `MAX_OUTPUT_DEPTH`, scanned without
    recursion and without parsing."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_OUTPUT_DEPTH:
                return True
        elif ch in "]}":
            depth -= 1
    return False


def _reject_constant(name: str) -> Any:
    raise ValueError(name)


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # "1e999" parses to infinity
        raise ValueError(text)
    return value


def renderable(text: str) -> str:
    """`text` with anything that cannot be written as UTF-8 (a lone surrogate) replaced."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def check_output(
    validator: CompiledSchema, text: str, max_tokens: int
) -> tuple[dict[str, Any] | None, list[str]]:
    """The parsed output and no errors, or no output and error lines that name the failing
    place and rule only (never the offending value, which is model text). Never raises."""
    try:
        if len(text.encode("utf-8", errors="replace")) > (
            OUTPUT_BYTES_PER_TOKEN * max_tokens + OUTPUT_BYTES_SLACK
        ):
            return None, ["output is too long"]
        if _too_deep(text):
            return None, ["output is nested too deeply"]
        try:
            data = json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)
        except ValueError:
            return None, ["output is not valid JSON"]
        if not isinstance(data, dict):
            return None, ["output must be a JSON object"]
        found = evaluate(
            validator.schema, data, budget=VALIDATION_BUDGET, max_failures=MAX_REPORTED_ERRORS
        )
        if not found.valid and found.failures[0].keyword == BUDGET_EXCEEDED:
            return None, ["output is too large for the schema"]
        if found.valid:
            # the value must be returnable: strict JSON (no NaN or infinity) in valid UTF-8
            try:
                json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except ValueError:  # includes UnicodeEncodeError
                return None, ["output cannot be returned as JSON"]
            return data, []
        # a failure names a place in the schema and a keyword, never a value
        return None, [
            f"{_safe_path(f.path)}: {f.keyword} constraint failed" for f in found.failures
        ]
    except Exception:  # RecursionError, MemoryError...
        return None, ["the schema could not be applied"]
