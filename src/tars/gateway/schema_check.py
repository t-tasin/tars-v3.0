"""Safe use of a caller's JSON schema and of the model output it describes.

A schema is caller input, and the model's output is model input: neither may make the
gateway fetch anything, run for long, or recurse without bound. This module

- refuses, before anything is reserved, a schema that is too large, too deep or has too many
  nodes, uses any keyword outside a fixed allow-list (which leaves out regular expressions),
  or refers to anything outside its own document;
- builds the validator (always Draft 2020-12) with a registry that can retrieve nothing;
- bounds the model's output (size and nesting) before it is parsed, and turns any failure of
  the checking itself into an ordinary schema failure.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import islice
from typing import Any

import jsonschema
from referencing import Registry
from referencing.exceptions import NoSuchResource

from tars.gateway.errors import InvalidRequest

MAX_SCHEMA_BYTES = 64 * 1024
MAX_SCHEMA_DEPTH = 32
MAX_SCHEMA_NODES = 2_000
MAX_OUTPUT_DEPTH = 64
MAX_ENUM_ENTRIES = 100
MAX_DATA_BYTES = 1024  # one `enum` entry or one `const`, serialised
MAX_REQUIRED_NAMES = 200
OUTPUT_BYTES_PER_TOKEN = 16
OUTPUT_BYTES_SLACK = 4096
# Two bounds on the work of applying a schema to an output, both decided before validating:
# weight x values (about 6 microseconds each, many small values) and weight x serialised
# bytes (the library builds each failing branch's error with a copy of the instance, so a
# large value costs memory and time per branch). Measured worst inputs at the limits are in
# the report and in tests/gateway/test_validation_bounds.py.
MAX_VALIDATION_WORK = 40_000
MAX_VALIDATION_BYTE_WORK = 50_000_000
MAX_REPORTED_ERRORS = 5

# The only keywords a schema object may use, grouped by what their value is. Everything else
# is refused by name: that covers regular expressions (`pattern`, `patternProperties`, which
# can take exponential time on a crafted value), `format`, `propertyNames`, `uniqueItems`
# (quadratic in the array), `$ref` and `$defs` (a reference can expand a small schema
# exponentially, or reach into data the walk never inspects), `$id`, `$anchor`,
# `$dynamicRef`, `$vocabulary`, `dependencies`, `dependentSchemas`, `contentSchema`,
# `unevaluated*`, `additionalItems`, `definitions` and anything unknown.
#
# With no references the schema is a tree, and each subschema is applied to each place in the
# instance at most once, so evaluating costs at most (schema nodes) x (instance values). That
# product is capped below (`MAX_VALIDATION_WORK`) before any validation runs.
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


def _retrieve_nothing(uri: str) -> Any:
    raise NoSuchResource(ref=uri)


_REGISTRY: Registry[Any] = Registry(retrieve=_retrieve_nothing)  # type: ignore[call-arg]


def _keyword_reason(key: Any) -> str:
    text = str(key)
    return "schema_keyword_" + (text if len(text) <= 40 and set(text) <= _KEY_CHARS else "?")


def _data_weight(key: str, value: Any) -> int:
    """The extra work a data keyword costs per value, after checking its size caps."""
    if key == "enum" and isinstance(value, list):
        if len(value) > MAX_ENUM_ENTRIES:
            raise InvalidRequest("schema_enum_too_large")
        for entry in value:
            _check_data_size(entry)
        return len(value)
    if key == "const":
        _check_data_size(value)
        return 1
    if key == "required" and isinstance(value, list):
        if len(value) > MAX_REQUIRED_NAMES:
            raise InvalidRequest("schema_required_too_long")
        return len(value)  # each name is looked up in the instance
    return 0


def _check_data_size(value: Any) -> None:
    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > MAX_DATA_BYTES:
        raise InvalidRequest("schema_data_too_large")


def _walk(schema: Any) -> int:
    """Visit every subschema reachable through the allowed keywords, by an explicit stack,
    refusing any keyword not allowed and any value of the wrong shape, with the depth and
    node caps applied as it goes. Data values (`enum`, `const`...) are not walked."""
    stack: list[tuple[Any, int]] = [(schema, 1)]
    nodes = 0
    weight = 0  # nodes plus the comparisons their data keywords make per value
    while stack:
        node, depth = stack.pop()
        nodes += 1
        weight += 1
        if nodes > MAX_SCHEMA_NODES:
            raise InvalidRequest("schema_too_many_nodes")
        if depth > MAX_SCHEMA_DEPTH:
            raise InvalidRequest("schema_too_deep")
        if isinstance(node, bool):
            continue
        if not isinstance(node, dict):
            raise InvalidRequest("schema_shape")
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
                weight += _data_weight(key, value)
                if key == "$schema" and value != DRAFT_2020_12:
                    raise InvalidRequest("schema_draft_not_supported")
            else:
                raise InvalidRequest(_keyword_reason(key))
    return weight


@dataclass(frozen=True)
class CompiledSchema:
    """A validator and its weight: the number of subschemas plus the comparisons their `enum`
    and `const` keywords make against each output value."""

    validator: Any
    nodes: int

    def iter_errors(self, data: Any) -> Any:
        return self.validator.iter_errors(data)


def _count_values(data: Any) -> int:
    """The number of JSON values in `data`, by an explicit stack."""
    stack = [data]
    count = 0
    while stack:
        value = stack.pop()
        count += 1
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return count


def build_validator(schema: dict[str, Any] | None) -> Any:
    """A Draft 2020-12 validator that can resolve only references inside `schema`, or None
    for no schema. Raises `InvalidRequest` for anything unsafe or malformed; nothing else
    escapes."""
    if schema is None:
        return None
    try:
        nodes = _walk(schema)
        if len(json.dumps(schema, ensure_ascii=False).encode("utf-8")) > MAX_SCHEMA_BYTES:
            raise InvalidRequest("schema_too_large")
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema, registry=_REGISTRY)
        return CompiledSchema(validator, nodes)
    except InvalidRequest:
        raise
    except Exception:  # SchemaError, RecursionError, MemoryError, odd values
        raise InvalidRequest("output_schema_invalid") from None


_SAFE_KEY = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
_KEY_CHARS = _SAFE_KEY | {"$"}


def _safe_path(path: Any) -> str:
    parts = []
    for part in path:
        text = str(part)
        parts.append(text[:40] if set(text) <= _SAFE_KEY else "?")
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
    validator: Any, text: str, max_tokens: int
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
        weight = getattr(validator, "nodes", 1)
        size = len(text.encode("utf-8", errors="replace"))
        if weight * _count_values(data) > MAX_VALIDATION_WORK:
            return None, ["output is too large for the schema"]
        if weight * size > MAX_VALIDATION_BYTE_WORK:
            return None, ["output is too large for the schema"]
        # Pull only as many errors as are reported, from the library's lazy iterator, and
        # describe each by its path and keyword alone (never `.message` or `.context`).
        found = list(islice(validator.iter_errors(data), MAX_REPORTED_ERRORS))
        if not found:
            # the value must be returnable: strict JSON (no NaN or infinity) in valid UTF-8
            try:
                json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except ValueError:  # includes UnicodeEncodeError
                return None, ["output cannot be returned as JSON"]
            return data, []
        return None, [
            f"{_safe_path(e.absolute_path)}: {e.validator} constraint failed" for e in found
        ]
    except Exception:  # RecursionError, MemoryError, an unresolvable reference...
        return None, ["the schema could not be applied"]
