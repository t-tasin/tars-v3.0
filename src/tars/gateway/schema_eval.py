"""A small, metered evaluator for the JSON schema keywords the gateway allows.

It decides whether a parsed JSON value satisfies a Draft 2020-12 schema that uses only the
allow-listed keywords (see `schema_check`), and where it does not. Every piece of work is
counted in steps before it is done, and the evaluation stops with the single failure
`validation_budget_exceeded` once the count passes the budget, so the work is bounded by what
is actually done rather than by an estimate. It builds no error objects and never formats the
instance or the schema: a failure is a keyword name and a path made of the schema's property
names, array indices, and `*` for an additional property (whose name comes from the instance).

The instance is what `json.loads` returns: `None`, `bool`, `int`, `float`, `str`, `list` and
`dict`. A float is read as the decimal its shortest text spells (`repr`), so `0.1` is one
tenth, the same value the caller is given back; all arithmetic on numbers is exact (Python
integers and `Fraction`), never binary floating point.

Semantics, keyword by keyword:

- boolean schema: `true` accepts everything, `false` nothing
- `type`: a name or a list of names among null, boolean, object, array, string, number,
  integer. A boolean is never a number; a number with a zero fraction (`1.0`) is an integer
- `enum`, `const`: JSON equality: numbers by value (`1` equals `1.0`), booleans never equal
  numbers, strings by code points, arrays by position, objects by the same keys with equal
  values
- `required`: every named property is present (objects only)
- `properties`: each named property that is present satisfies its subschema (objects only)
- `additionalProperties`: every property not named in `properties` satisfies the subschema
  (objects only)
- `prefixItems`: each item satisfies the subschema at its position, for as many items as there
  are (arrays only)
- `items`: every item after those `prefixItems` covers satisfies the subschema (arrays only)
- `contains`: at least one item satisfies the subschema, so an empty array fails (arrays only)
- `allOf`: every subschema is satisfied; `anyOf`: at least one; `oneOf`: exactly one
- `not`: the subschema is not satisfied
- `if`, `then`, `else`: when `if` is present, the value must satisfy `then` (if present) when it
  satisfies `if`, and `else` (if present) when it does not; `then` and `else` without `if` do
  nothing
- `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`: exact comparison (numbers only)
- `multipleOf`: the quotient is an integer, computed exactly as a rational (numbers only)
- `minLength`, `maxLength`: string length in Unicode code points (strings only)
- `minItems`, `maxItems`, `minProperties`, `maxProperties`: size bounds (arrays, objects)
- `title`, `description`, `default`, `examples`, `$comment`, `$schema`: ignored

A keyword that applies to one kind of value is satisfied by every other kind. A value that
holds a number that is not finite (NaN, an infinity: not JSON) is invalid under every schema,
with the single failure `value_not_json`, before any keyword is looked at.

Metering (each charge is made before the work it pays for):

- the check that every number is finite: one step per array or object, plus one per four
  values in it;
- one step per subschema applied to a value, plus one per keyword in it;
- one step per property or item visited by `properties`, `additionalProperties`,
  `prefixItems`, `items` and `contains`; one per name checked by `required`;
- `enum` and `const`: one per comparison, one per compared value, one per 64 characters of
  a compared string;
- comparing two numbers: one step when Python's own comparison is exact (two floats, two
  integers, or a float and an integer up to 2**53), otherwise 16 plus a share for the size
  of each (by bits for an integer, by decimal exponent for a float);
- `multipleOf`: one step for two integers, otherwise 32 plus twice those shares;
- lengths cost nothing more, because Python stores a string's length.

The evaluation recurses once per schema level only (instance depth never adds a frame, and
equality walks by an explicit stack), so the schema depth cap bounds the stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

MAX_FAILURES = 5
BUDGET_EXCEEDED = "validation_budget_exceeded"
NOT_JSON = "value_not_json"
TYPE_NAMES = frozenset({"null", "boolean", "object", "array", "string", "number", "integer"})
_SIZE_KEYWORDS = frozenset(
    {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}
)
_BOUND_KEYWORDS = frozenset({"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})

Path = tuple[str | int, ...]


class SchemaShapeError(ValueError):
    """A keyword's value is not of the kind the keyword needs."""


@dataclass(frozen=True)
class Failure:
    keyword: str
    path: Path


@dataclass(frozen=True)
class EvalResult:
    valid: bool
    failures: tuple[Failure, ...]
    steps_used: int


class _Over(Exception):
    """The step budget is spent."""


class _Enough(Exception):
    """As many failures as are reported are collected; the value is invalid."""


# ---------------------------------------------------------------- schema shapes


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and value == value and abs(value) != float("inf")


def _is_size(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def check_keyword_shapes(node: dict[str, Any]) -> None:
    """Refuse a schema object whose plain keywords have values of the wrong kind (what the
    Draft 2020-12 meta-schema requires, except that sizes must be written as integers)."""
    for key, value in node.items():
        ok = True
        if key == "type":
            names = [value] if isinstance(value, str) else value
            ok = (
                isinstance(names, list)
                and bool(names)
                and all(isinstance(n, str) and n in TYPE_NAMES for n in names)
                and len(set(names)) == len(names)
            )
        elif key == "required":
            ok = (
                isinstance(value, list)
                and all(isinstance(n, str) for n in value)
                and len(set(value)) == len(value)
            )
        elif key in ("enum", "examples"):
            ok = isinstance(value, list)
        elif key in ("title", "description", "$comment", "$schema"):
            ok = isinstance(value, str)
        elif key in _BOUND_KEYWORDS:
            ok = _is_number(value)
        elif key == "multipleOf":
            ok = _is_number(value) and value > 0
        elif key in _SIZE_KEYWORDS:
            ok = _is_size(value)
        if not ok:
            raise SchemaShapeError(key)


# ---------------------------------------------------------------- values


def _kind(x: Any) -> str:
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "boolean"
    if isinstance(x, int | float):
        return "number"
    if isinstance(x, str):
        return "string"
    if isinstance(x, list):
        return "array"
    if isinstance(x, dict):
        return "object"
    raise TypeError("not a JSON value")


_EXACT_IN_FLOAT = 2**53  # every integer up to this size is a float exactly


def _exact(x: int | float) -> int | Fraction:
    """A number's exact value: an integer as itself, a float as the decimal its shortest text
    spells."""
    return x if isinstance(x, int) else Fraction(repr(x))


def _native_order_is_exact(a: int | float, b: int | float) -> bool:
    """Whether Python's own comparison of `a` and `b` gives the order of their exact values.

    Two floats: rounding a decimal to a float never reverses an order, and a float's shortest
    text rounds back to that float, so floats compare as their texts do. Two integers: exact.
    An integer that a float holds exactly against a float: the same argument."""
    if isinstance(a, float) and isinstance(b, float):
        return True
    if isinstance(a, int) and isinstance(b, int):
        return True
    n = a if isinstance(a, int) else b
    return -_EXACT_IN_FLOAT <= n <= _EXACT_IN_FLOAT


def _compare_cost(a: int | float, b: int | float) -> int:
    """Steps for comparing two numbers: one when Python's comparison is exact, more (by size)
    when one side must become a fraction."""
    if _native_order_is_exact(a, b):
        return 1
    return 16 + _size_cost(a) + _size_cost(b)


def _size_cost(x: int | float) -> int:
    """How much bigger than a small number `x` is to compute with exactly: by bits for an
    integer, by the decimal exponent for a float (its fraction's terms grow with it)."""
    if isinstance(x, int):
        return x.bit_length() // 512
    if x == 0:
        return 0
    return int(abs(math.log10(abs(x)))) // 4


def _compare(a: int | float, b: int | float) -> int:
    """-1, 0 or 1 as the exact value of `a` is below, equal to or above that of `b`."""
    if not _native_order_is_exact(a, b):
        a, b = _exact(a), _exact(b)  # type: ignore[assignment]
    return (a > b) - (a < b)


def _is_type(inst: Any, name: str) -> bool:
    kind = _kind(inst)
    if name == kind:
        return True
    # integer: a number with no fractional part, whatever its spelling (`1.0` is an integer)
    return name == "integer" and kind == "number" and (isinstance(inst, int) or inst.is_integer())


Handler = Callable[["_Evaluator", dict[str, Any], Any, Any, Path, bool], bool]


class _Evaluator:
    __slots__ = ("budget", "failures", "max_failures", "steps")

    def __init__(self, budget: int, max_failures: int) -> None:
        self.budget = budget
        self.max_failures = max_failures
        self.steps = 0
        self.failures: list[Failure] = []

    # -- metering and failures

    def charge(self, n: int = 1) -> None:
        self.steps += n
        if self.steps > self.budget:
            raise _Over

    def fail(self, keyword: str, path: Path, rec: bool) -> bool:
        if rec:
            self.failures.append(Failure(keyword, path))
            if len(self.failures) >= self.max_failures:
                raise _Enough
        return False

    def is_json(self, value: Any) -> bool:
        """Whether every number in `value` is finite (NaN and infinities are not JSON, and no
        keyword is defined for them). One step per container plus one per four values in it,
        charged before the container is read; containers wait on an explicit stack."""
        if isinstance(value, float):
            return math.isfinite(value)
        if not isinstance(value, list | dict):
            return True
        stack: list[Any] = [value]
        while stack:
            container = stack.pop()
            self.charge(1 + len(container) // 4)
            for item in container.values() if isinstance(container, dict) else container:
                if isinstance(item, float):
                    if not math.isfinite(item):
                        return False
                elif isinstance(item, list | dict):
                    stack.append(item)
        return True

    # -- equality, by an explicit stack

    def equal(self, a: Any, b: Any) -> bool:
        self.charge()
        stack = [(a, b)]
        while stack:
            x, y = stack.pop()
            self.charge()
            kind = _kind(x)
            if kind != _kind(y):
                return False
            if kind == "number":
                self.charge(_compare_cost(x, y))
                if _compare(x, y) != 0:
                    return False
            elif kind == "string":
                self.charge(min(len(x), len(y)) // 64)
                if x != y:
                    return False
            elif kind == "array":
                if len(x) != len(y):
                    return False
                stack.extend(zip(x, y, strict=True))
            elif kind == "object":
                if len(x) != len(y):
                    return False
                for k, v in x.items():
                    self.charge()
                    if k not in y:
                        return False
                    stack.append((v, y[k]))
            elif x is not y:  # null, boolean
                return False
        return True

    # -- the walk: one frame per schema level

    def check(self, schema: Any, inst: Any, path: Path, rec: bool) -> bool:
        """Whether `inst` satisfies `schema`. With `rec`, failures are recorded and every
        keyword is evaluated; without it, the first failing keyword ends the check."""
        if schema is True:
            self.charge()
            return True
        if schema is False:
            self.charge()
            return self.fail("false", path, rec)
        self.charge(1 + len(schema))
        ok = True
        for key, value in schema.items():
            handler = _KEYWORDS.get(key)
            if handler is not None and not handler(self, schema, value, inst, path, rec):
                if not rec:
                    return False
                ok = False
        return ok

    def type_(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        names = [value] if isinstance(value, str) else value
        for name in names:
            if _is_type(inst, name):
                return True
        return self.fail("type", path, rec)

    def enum(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        for entry in value:
            if self.equal(entry, inst):
                return True
        return self.fail("enum", path, rec)

    def const(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        return self.equal(value, inst) or self.fail("const", path, rec)

    def required(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, dict):
            return True
        self.charge(1 + len(value))
        for name in value:
            if name not in inst:
                return self.fail("required", path, rec)
        return True

    def properties(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, dict):
            return True
        ok = True
        for name, sub in value.items():
            self.charge()
            if name in inst and not self.check(sub, inst[name], (*path, name), rec):
                if not rec:
                    return False
                ok = False
        return ok

    def additional_properties(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, dict):
            return True
        named = schema.get("properties", {})
        ok = True
        for name, item in inst.items():
            self.charge()
            if name not in named and not self.check(value, item, (*path, "*"), rec):
                if not rec:
                    return False
                ok = False
        return ok

    def prefix_items(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, list):
            return True
        ok = True
        for i in range(min(len(value), len(inst))):
            self.charge()
            if not self.check(value[i], inst[i], (*path, i), rec):
                if not rec:
                    return False
                ok = False
        return ok

    def items(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        if not isinstance(inst, list):
            return True
        ok = True
        for i in range(len(schema.get("prefixItems", ())), len(inst)):
            self.charge()
            if not self.check(value, inst[i], (*path, i), rec):
                if not rec:
                    return False
                ok = False
        return ok

    def contains(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, list):
            return True
        for item in inst:
            self.charge()
            if self.check(value, item, path, False):
                return True
        return self.fail("contains", path, rec)

    def all_of(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        ok = True
        for sub in value:
            if not self.check(sub, inst, path, rec):
                if not rec:
                    return False
                ok = False
        return ok

    def any_of(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        for sub in value:
            if self.check(sub, inst, path, False):
                return True
        return self.fail("anyOf", path, rec)

    def one_of(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        matches = 0
        for sub in value:
            if self.check(sub, inst, path, False):
                matches += 1
                if matches > 1:
                    break
        return matches == 1 or self.fail("oneOf", path, rec)

    def not_(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        return not self.check(value, inst, path, False) or self.fail("not", path, rec)

    def if_(self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool) -> bool:
        branch = "then" if self.check(value, inst, path, False) else "else"
        if branch in schema:
            return self.check(schema[branch], inst, path, rec)
        return True

    # -- numbers (the four bounds are made by `_bound` below)

    def multiple_of(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if _kind(inst) != "number":
            return True
        if isinstance(inst, int) and isinstance(value, int):
            self.charge(1 + _size_cost(inst) + _size_cost(value))
            multiple = inst % value == 0
        else:
            self.charge(32 + 2 * (_size_cost(inst) + _size_cost(value)))
            multiple = (Fraction(_exact(inst)) / _exact(value)).denominator == 1
        return multiple or self.fail("multipleOf", path, rec)

    # -- sizes

    def min_length(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        return not isinstance(inst, str) or len(inst) >= value or self.fail("minLength", path, rec)

    def max_length(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        return not isinstance(inst, str) or len(inst) <= value or self.fail("maxLength", path, rec)

    def min_items(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        return not isinstance(inst, list) or len(inst) >= value or self.fail("minItems", path, rec)

    def max_items(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        return not isinstance(inst, list) or len(inst) <= value or self.fail("maxItems", path, rec)

    def min_properties(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, dict) or len(inst) >= value:
            return True
        return self.fail("minProperties", path, rec)

    def max_properties(
        self, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if not isinstance(inst, dict) or len(inst) <= value:
            return True
        return self.fail("maxProperties", path, rec)


def _bound(keyword: str, holds: Callable[[int], bool]) -> Handler:
    """A numeric bound keyword: `holds(order)`, where `order` is -1, 0 or 1 as the instance's
    exact value is below, at or above the bound."""

    def handler(
        ev: _Evaluator, schema: dict[str, Any], value: Any, inst: Any, path: Path, rec: bool
    ) -> bool:
        if _kind(inst) != "number":
            return True
        ev.charge(_compare_cost(inst, value))
        return holds(_compare(inst, value)) or ev.fail(keyword, path, rec)

    return handler


_KEYWORDS: dict[str, Handler] = {
    "type": _Evaluator.type_,
    "enum": _Evaluator.enum,
    "const": _Evaluator.const,
    "required": _Evaluator.required,
    "properties": _Evaluator.properties,
    "additionalProperties": _Evaluator.additional_properties,
    "prefixItems": _Evaluator.prefix_items,
    "items": _Evaluator.items,
    "contains": _Evaluator.contains,
    "allOf": _Evaluator.all_of,
    "anyOf": _Evaluator.any_of,
    "oneOf": _Evaluator.one_of,
    "not": _Evaluator.not_,
    "if": _Evaluator.if_,
    "minimum": _bound("minimum", lambda order: order >= 0),
    "maximum": _bound("maximum", lambda order: order <= 0),
    "exclusiveMinimum": _bound("exclusiveMinimum", lambda order: order > 0),
    "exclusiveMaximum": _bound("exclusiveMaximum", lambda order: order < 0),
    "multipleOf": _Evaluator.multiple_of,
    "minLength": _Evaluator.min_length,
    "maxLength": _Evaluator.max_length,
    "minItems": _Evaluator.min_items,
    "maxItems": _Evaluator.max_items,
    "minProperties": _Evaluator.min_properties,
    "maxProperties": _Evaluator.max_properties,
}
EVALUATED_KEYWORDS = frozenset(_KEYWORDS) | {"then", "else"}
IGNORED_KEYWORDS = frozenset({"title", "description", "default", "examples", "$comment", "$schema"})


def evaluate(
    schema: Any, instance: Any, *, budget: int, max_failures: int = MAX_FAILURES
) -> EvalResult:
    """Whether `instance` satisfies `schema` (a schema already checked by `schema_check`), and
    at most `max_failures` places where it does not. Spending more than `budget` steps ends
    the evaluation as invalid with the single failure `validation_budget_exceeded`."""
    evaluator = _Evaluator(budget, max_failures)
    try:
        if not evaluator.is_json(instance):
            return EvalResult(False, (Failure(NOT_JSON, ()),), evaluator.steps)
        valid = evaluator.check(schema, instance, (), True)
    except _Over:
        return EvalResult(False, (Failure(BUDGET_EXCEEDED, ()),), evaluator.steps)
    except _Enough:
        valid = False
    return EvalResult(valid, tuple(evaluator.failures), evaluator.steps)
