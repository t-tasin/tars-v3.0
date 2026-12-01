"""Reading configuration files so that money is never a binary float or a misread number.

A plain YAML loader turns `0.1` into a float, which cannot hold most decimal prices
exactly, reads `010` as 8 and `1:30` as 90, and lets a repeated key silently replace
an earlier one. The loader here:

- reads a plain decimal with a fractional part directly from its text into a `Decimal`;
- reads only plain integers (`0` or digits without a leading zero) as integers; any
  other number-looking scalar (octal, hex, binary, sexagesimal, underscores, exponents,
  a leading or trailing dot, `.inf`, `.nan`) stays a string, which `to_money` refuses;
- refuses a mapping that repeats a key, at any depth.

`to_money` is the one conversion every configuration model uses for a price or amount.
"""

from __future__ import annotations

import re
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Underflow,
)
from pathlib import Path
from typing import Any

import yaml

_PLAIN_INT = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$")
_PLAIN_DECIMAL = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)\.[0-9]+$")
_PLAIN_NUMBER = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
MAX_FRACTION_DIGITS = 12
MAX_INTEGER_DIGITS = 18

# Exact arithmetic: ample precision, and any rounding or other numeric trouble raises.
# Money limited to the digits above always fits, so nothing here ever rounds.
EXACT_CONTEXT = Context(
    prec=60,
    rounding=ROUND_HALF_EVEN,
    Emin=-999,
    Emax=999,
    traps=[Inexact, Rounded, InvalidOperation, DivisionByZero, Overflow, Underflow],
)
_INT_TAG = "tag:yaml.org,2002:int"
_FLOAT_TAG = "tag:yaml.org,2002:float"


class _StrictLoader(yaml.SafeLoader):
    """A safe YAML loader with the restrictions described in the module docstring."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        self.flatten_mapping(node)
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError:
                continue  # an unhashable key is reported by the parent constructor
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"duplicate key {key!r} at line {key_node.start_mark.line + 1}",
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


# Replace the number resolvers: only plain integers and plain decimals are numbers.
_StrictLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in rules if tag not in (_INT_TAG, _FLOAT_TAG)]
    for first, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_StrictLoader.add_implicit_resolver(_INT_TAG, _PLAIN_INT, list("-+0123456789"))
_StrictLoader.add_implicit_resolver(_FLOAT_TAG, _PLAIN_DECIMAL, list("-+0123456789"))


def _construct_decimal(loader: yaml.SafeLoader, node: yaml.Node) -> Decimal:
    return Decimal(str(loader.construct_scalar(node)))  # type: ignore[arg-type]


_StrictLoader.add_constructor(_FLOAT_TAG, _construct_decimal)


def load_yaml(text: str) -> Any:
    """Parse YAML text; decimals come back as `Decimal`, never as `float`."""
    return yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - a safe-loader subclass


def load_yaml_file(path: Path) -> Any:
    return load_yaml(path.read_text())


def to_money(value: object) -> Decimal:
    """An exact `Decimal` from a plain-decimal string, an int or a `Decimal`.

    A float or a bool is refused with `TypeError`: a float that reached this point has
    already lost digits. A string must be plain decimal notation (optional sign, digits
    without a leading zero unless the integer part is `0`, optionally one `.` and
    digits); octal-looking, hex, sexagesimal, underscore, exponent and leading-dot forms
    are refused with `ValueError`.
    """
    if isinstance(value, bool | float):
        raise TypeError(f"money must not be a {type(value).__name__}")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        if not _PLAIN_NUMBER.fullmatch(value):
            raise ValueError(f"{value!r} is not a plain decimal number")
        result = Decimal(value)
    else:
        raise TypeError(f"money must be a string, int or Decimal, not {type(value).__name__}")
    check_money_digits(result)
    return result


def check_money_digits(value: Decimal) -> None:
    """Refuse a value that is not finite or has more digits than money may carry
    (12 after the point, 18 before it), so exact arithmetic on it can never round."""
    if not value.is_finite():
        raise ValueError("money must be finite")
    sign, digits, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    fraction = max(0, -exponent)
    integer = max(0, len(digits) + exponent)
    if fraction > MAX_FRACTION_DIGITS or integer > MAX_INTEGER_DIGITS:
        raise ValueError(
            f"money has too many digits (at most {MAX_INTEGER_DIGITS} before and "
            f"{MAX_FRACTION_DIGITS} after the point)"
        )
