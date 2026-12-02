"""Safe use of a caller's JSON schema and of the model output it describes.

A schema is caller input, and the model's output is model input: neither may make the
gateway fetch anything, run for long, or recurse without bound. This module

- refuses, before anything is reserved, a schema that is too large, too deep or has too many
  nodes, uses any keyword outside a fixed allow-list (which leaves out regular expressions),
  or refers to anything outside its own document. The schema is caller data of any size (up
  to the request body cap), so every check that walks it counts the values and characters
  it is about to visit (`SchemaMeter`) and stops as soon as the schema is known to be beyond
  `MAX_SCHEMA_BYTES`; list lengths are compared with their caps before a list is read, and
  the schema is written out to measure it exactly only after that;
- applies the schema with the gateway's own metered evaluator (`schema_eval`, Draft 2020-12
  semantics for the allowed keywords), whose work is counted as it is done and stops at a
  fixed budget, and which never formats the output or the schema;
- bounds the model's output in bytes before it is parsed, refuses a number literal in it
  longer than `MAX_NUMBER_CHARS` without converting it, and turns any failure of the checking
  itself into an ordinary schema failure.

Numbers are limited differently in the two inputs. In an output, by the length of the
literal, before it is converted. In a schema, by value only, because the request parser has
already turned the text into numbers: an integer must be below 10**40 in size (the same 40
digits), and a float must be finite; a float literal of any length is accepted as the
double it rounds to (`1.<a thousand digits>` is read as `1.1111111111111112`), and costs the
parser no more than its length.

Cost of checking one output, end to end (the bound the gateway relies on), all bounded by
`MAX_OUTPUT_BYTES` and none of it charged to the budget except the last:
- the encoding of the text for its size (C, linear: under 1 ms at the cap);
- the search for a long run of number characters (a C regular expression, linear: about
  1 to 6 ms at the cap on ordinary text, up to about 18 ms on text dense with long floats,
  and up to about 28 ms on text built to defeat it, runs of 40 number characters each
  followed by one other character);
- the parse: the parser is C, but every number with a fraction or exponent goes through a
  Python hook (`_finite_float`), and so does every integer once a long run was found
  (`_bounded_int`), so 512 KiB of numbers takes up to about 40 ms; other shapes stay under
  about 30 ms;
- the evaluator, whose every step, including the scan for values that cannot be returned,
  is charged against `VALIDATION_BUDGET` (at most about 0.1 s).
Nothing is serialised again: the value returned is the value checked. The cyclic garbage
collector is left on throughout; the service freezes what it holds at startup (see the
application), so a full collection inside a check walks only objects made since then.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from tars.gateway.errors import InvalidRequest
from tars.gateway.schema_eval import (
    BUDGET_EXCEEDED,
    MAX_NUMBER_CHARS,
    NOT_JSON,
    TOO_DEEP,
    check_keyword_shapes,
    evaluate,
)

MAX_SCHEMA_BYTES = 64 * 1024
MAX_SCHEMA_DEPTH = 32
MAX_SCHEMA_NODES = 2_000
MAX_OUTPUT_DEPTH = 64
MAX_ENUM_ENTRIES = 100
MAX_DATA_BYTES = 1024  # one `enum` entry or one `const`, serialised
MAX_REQUIRED_NAMES = 200
OUTPUT_BYTES_PER_TOKEN = 16
OUTPUT_BYTES_SLACK = 4096
# An absolute cap on an output's size, whatever its token budget (see the module docstring
# and the report of measurements in tests/gateway/test_validation_bounds.py).
MAX_OUTPUT_BYTES = 512 * 1024
# The evaluator's step budget for one output, and the cost per step it was derived from:
# the costliest shapes measured take at most `MEASURED_SECONDS_PER_STEP`, so a whole budget
# is at most about 0.1 s of evaluation.
#
# What it accepts: because the scan charges a step for every two keys of an object (see the
# metering notes in schema_eval), a plain list of small records reaches the budget before
# the size cap. A list of three-field records typed `integer`, `string` and `boolean`, all
# required, is accepted up to 11,880 records (512 KB); a list of `{"a": 1, "b": 2}` records
# typed `integer`, up to 14,814 (267 KB). Charged one step per four keys, like array
# entries, the first would reach the size cap at 12,144 records and the second the budget at
# 15,583: the key charge refuses answers between those sizes, because their keys are real
# work. test_the_largest_list_of_records_the_budget_accepts pins both sizes.
VALIDATION_BUDGET = 300_000
MEASURED_SECONDS_PER_STEP = 0.35e-6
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


def _check_list_caps(node: dict[str, Any]) -> None:
    """The length caps of the data lists, compared before any list is read."""
    enum, required = node.get("enum"), node.get("required")
    if isinstance(enum, list) and len(enum) > MAX_ENUM_ENTRIES:
        raise InvalidRequest("schema_enum_too_large")
    if isinstance(required, list) and len(required) > MAX_REQUIRED_NAMES:
        raise InvalidRequest("schema_required_too_long")


def _check_data_caps(key: str, value: Any) -> None:
    """The size caps of the data keywords (their lengths were checked by `_check_list_caps`,
    and their values are already counted, so each entry written out here is bounded)."""
    if key == "enum" and isinstance(value, list):
        for entry in value:
            _check_data_size(entry)
    elif key == "const":
        _check_data_size(value)


def _check_data_size(value: Any) -> None:
    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > MAX_DATA_BYTES:
        raise InvalidRequest("schema_data_too_large")


_INT_LIMIT = 10**MAX_NUMBER_CHARS

# The most JSON values (objects, arrays, strings, numbers, true, false, null) an accepted
# schema can hold. Written out, a value with `n` values inside it (itself included) takes at
# least `2n - 1` bytes: a scalar at least one, and an array or object its two brackets, plus
# its entries, plus a separator before every entry after the first. So a schema within
# `MAX_SCHEMA_BYTES` holds at most `(MAX_SCHEMA_BYTES + 1) // 2` values, and this cap can only
# refuse a schema that the byte cap would refuse too. It lets the checks stop as soon as a
# schema is known to be too large, without writing it out first.
MAX_SCHEMA_VALUES = (MAX_SCHEMA_BYTES + 1) // 2


class SchemaMeter:
    """Counts what the schema checks are about to visit, and refuses as `schema_too_large`
    as soon as the count shows the schema could not fit `MAX_SCHEMA_BYTES`: more values than
    `MAX_SCHEMA_VALUES`, or more string characters (keys and values) than the byte cap,
    since every character is at least one byte written out. Values are counted before they
    are read: a container's entries are paid for, by its length, before any is visited."""

    __slots__ = ("chars", "values")

    def __init__(self) -> None:
        self.values = 0
        self.chars = 0

    def count(self, n: int) -> None:
        if self.values + n > MAX_SCHEMA_VALUES:
            raise InvalidRequest("schema_too_large")
        self.values += n

    def text(self, s: str) -> None:
        if self.chars + len(s) > MAX_SCHEMA_BYTES:
            raise InvalidRequest("schema_too_large")
        self.chars += len(s)


def check_schema_data(value: Any, meter: SchemaMeter | None = None) -> None:
    """Every value in a keyword's data is JSON the evaluator can use in bounded time: no
    number that is not finite, no integer of more than `MAX_NUMBER_CHARS` digits, and nothing
    that is not a JSON type. Walked by an explicit stack, counted by `meter` (a new one if
    none is given, which counts `value` itself; a given meter has already counted it)."""
    if meter is None:
        meter = SchemaMeter()
        meter.count(1)
    stack = [value]
    while stack:
        x = stack.pop()
        if x is None or isinstance(x, bool):
            continue
        if isinstance(x, str):
            meter.text(x)
        elif isinstance(x, int):
            if not -_INT_LIMIT < x < _INT_LIMIT:
                raise InvalidRequest("schema_number_too_long")
        elif isinstance(x, float):
            if not math.isfinite(x):
                raise InvalidRequest("schema_number_not_finite")
        elif isinstance(x, list):
            meter.count(len(x))
            stack.extend(x)
        elif isinstance(x, dict):
            meter.count(len(x))
            for k in x:
                if not isinstance(k, str):
                    raise InvalidRequest("schema_shape")
                meter.text(k)
            stack.extend(x.values())
        else:
            raise InvalidRequest("schema_shape")


def _walk(schema: Any, meter: SchemaMeter) -> None:
    """Visit every subschema reachable through the allowed keywords, by an explicit stack,
    refusing any keyword not allowed and any value of the wrong shape, with the depth and
    node caps applied as it goes. Every value of the schema, subschema or data, is counted
    by `meter` once, before it is read; the data keywords' values are checked by
    `check_schema_data` after their lengths are compared with their caps."""
    meter.count(1)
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
        meter.count(len(node))
        for key in node:
            if isinstance(key, str):  # any other key is refused below, by name
                meter.text(key)
        _check_list_caps(node)
        for key, value in node.items():
            if key in PLAIN_KEYWORDS:
                check_schema_data(value, meter)
        check_keyword_shapes(node)
        for key, value in node.items():
            if key in SUBSCHEMA_KEYWORDS:
                stack.append((value, depth + 1))
            elif key in SUBSCHEMA_LIST_KEYWORDS:
                if not isinstance(value, list) or not value:
                    raise InvalidRequest("schema_shape")
                meter.count(len(value))
                stack.extend((sub, depth + 1) for sub in value)
            elif key in SUBSCHEMA_MAP_KEYWORDS:
                if not isinstance(value, dict):
                    raise InvalidRequest("schema_shape")
                meter.count(len(value))
                for name in value:
                    if isinstance(name, str):
                        meter.text(name)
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
        # Counted as it is walked, so the schema is written out (to measure it exactly) only
        # once its values and characters are known to be within what the byte cap allows.
        _walk(schema, SchemaMeter())
        text = json.dumps(schema, ensure_ascii=False, allow_nan=False)
        if len(text.encode("utf-8")) > MAX_SCHEMA_BYTES:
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


def _reject_constant(name: str) -> Any:
    raise ValueError(name)


class _NumberTooLong(Exception):
    """A number literal in the output is longer than `MAX_NUMBER_CHARS`."""


def _bounded_int(text: str) -> int:
    if len(text) - text.startswith("-") > MAX_NUMBER_CHARS:  # refused before converting
        raise _NumberTooLong
    return int(text)


class _NumberOutOfRange(Exception):
    """A number in the output is valid JSON but beyond the range of a double."""


def _finite_float(text: str) -> float:
    """The double a number literal with a fraction or exponent reads as. A literal beyond the
    double range (`1e400`, `1.7976931348623159e308`) is refused, since its value cannot be
    returned; one too small for a double (`1e-99999`) reads as zero, which is the value the
    caller receives and the value the schema judges (so `exclusiveMinimum: 0` refuses it)."""
    if len(text) - text.startswith("-") > MAX_NUMBER_CHARS:
        raise _NumberTooLong
    value = float(text)
    if not math.isfinite(value):  # "1e999" parses to infinity
        raise _NumberOutOfRange
    return value


# A run of more than `MAX_NUMBER_CHARS` characters that can make up a number literal. When the
# text has none, no literal can be too long and the parser's own (C) number conversion is
# used; otherwise every literal goes through the checking hooks above.
_LONG_NUMBER_RUN = re.compile("[0-9.eE+]{" + str(MAX_NUMBER_CHARS + 1) + "}")


def _parse(text: str) -> Any:
    if _LONG_NUMBER_RUN.search(text) is None:
        return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        parse_int=_bounded_int,
    )


_REFUSED = {
    NOT_JSON: "output cannot be returned as JSON",
    TOO_DEEP: "output is nested too deeply",
    BUDGET_EXCEEDED: "output is too large for the schema",
}


def renderable(text: str) -> str:
    """`text` with anything that cannot be written as UTF-8 (a lone surrogate) replaced."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def check_output(
    validator: CompiledSchema, text: str, max_tokens: int
) -> tuple[dict[str, Any] | None, list[str]]:
    """The parsed output and no errors, or no output and error lines that name the failing
    place and rule only (never the offending value, which is model text). Never raises.

    The budget covers the scan of the whole value as well as the schema's keywords, and the
    scan charges two steps for every array and object. An output made of very many small
    containers (about 150,000, for example 512 KiB of `[]` or of short one-element nests)
    therefore spends the budget before any keyword is applied, and is refused as "output is
    too large for the schema" whatever the schema, even `{"type": "object"}`. The caller
    cannot predict this from the schema; like any schema failure it gets the one retry."""
    try:
        if len(text) > MAX_OUTPUT_BYTES:  # every character is at least one byte
            return None, ["output is too long"]
        size = len(text.encode("utf-8", errors="replace"))
        if size > min(MAX_OUTPUT_BYTES, OUTPUT_BYTES_PER_TOKEN * max_tokens + OUTPUT_BYTES_SLACK):
            return None, ["output is too long"]
        try:
            data = _parse(text)
        except _NumberTooLong:
            return None, ["output has a number that is too long"]
        except _NumberOutOfRange:
            return None, ["output has a number out of range"]
        except RecursionError:  # the parser's own guard against deep nesting
            return None, ["output is nested too deeply"]
        except ValueError:
            return None, ["output is not valid JSON"]
        if not isinstance(data, dict):
            return None, ["output must be a JSON object"]
        # The evaluator first scans the value for anything that could not be returned (a lone
        # surrogate, nesting beyond the cap), charged like the rest; the value returned is the
        # value checked, so it is never serialised again here.
        found = evaluate(
            validator.schema,
            data,
            budget=VALIDATION_BUDGET,
            max_failures=MAX_REPORTED_ERRORS,
            max_depth=MAX_OUTPUT_DEPTH,
        )
        if found.valid:
            return data, []
        if found.failures[0].keyword in _REFUSED:
            return None, [_REFUSED[found.failures[0].keyword]]
        # a failure names a place in the schema and a keyword, never a value
        return None, [
            f"{_safe_path(f.path)}: {f.keyword} constraint failed" for f in found.failures
        ]
    except Exception:  # RecursionError, MemoryError...
        return None, ["the schema could not be applied"]
