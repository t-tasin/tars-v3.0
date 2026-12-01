"""Reading configuration files so that money is never a binary float.

A plain YAML loader turns `0.1` into a float, which cannot hold most decimal prices
exactly. The loader here reads every YAML float directly from its text into a
`Decimal`, so no float exists at any point, and `to_money` is the one conversion every
configuration model uses for a price or an amount.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml


class _DecimalLoader(yaml.SafeLoader):
    """A safe YAML loader whose floats are `Decimal`s built from the written text."""


def _construct_decimal(loader: yaml.SafeLoader, node: yaml.Node) -> Decimal:
    text = str(loader.construct_scalar(node)).replace("_", "")
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError(f"not a decimal number: {text!r}") from None
    if not value.is_finite():
        raise ValueError(f"not a finite number: {text!r}")
    return value


_DecimalLoader.add_constructor("tag:yaml.org,2002:float", _construct_decimal)


def load_yaml(text: str) -> Any:
    """Parse YAML text; floats come back as `Decimal`, never as `float`."""
    return yaml.load(text, Loader=_DecimalLoader)  # noqa: S506 - a safe-loader subclass


def load_yaml_file(path: Path) -> Any:
    return load_yaml(path.read_text())


def to_money(value: object) -> Decimal:
    """An exact `Decimal` from a string, an int or a `Decimal`.

    A float or a bool is refused with `TypeError`: a float that reached this point has
    already lost digits, and silently accepting it would hide that.
    """
    if isinstance(value, bool | float):
        raise TypeError(f"money must not be a {type(value).__name__}")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"not a decimal number: {value!r}") from None
    else:
        raise TypeError(f"money must be a string, int or Decimal, not {type(value).__name__}")
    if not result.is_finite():
        raise ValueError("money must be finite")
    return result
