"""Price table and model aliases: the data that turns token usage into money.

Money is `Decimal`. A cost or a worst-case bound is computed exactly and returned
unrounded: all arithmetic runs in this module's own decimal context (60 digits, with
the Inexact and Rounded traps on), so the caller's context cannot change a result and
any loss of precision raises instead of rounding. The only rounding in this module is
`round_up_micro`, which quantises to six decimals (the database's NUMERIC(14,6)) with
ROUND_CEILING, so a stored amount is never below the true figure.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import (
    ROUND_CEILING,
    Context,
    Decimal,
    InvalidOperation,
    Overflow,
    localcontext,
)
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from tars.core.yamlio import EXACT_CONTEXT, check_money_digits, load_yaml_file, to_money

Tier = Literal["base", "upper"]
InputRate = Literal["input", "cache_write_5m", "max_input_side"]

_MICRO = Decimal("0.000001")
_INPUT_RATES = ("input", "cache_write_5m", "max_input_side")
_TIERS = ("base", "upper")
_EXACT = EXACT_CONTEXT
# For the one deliberate rounding: round up, never trapping on the rounding itself.
_ROUND_UP = Context(
    prec=60, rounding=ROUND_CEILING, Emin=-999, Emax=999, traps=[InvalidOperation, Overflow]
)


class PriceTableError(Exception):
    """A price file is malformed, or a request names something the table lacks."""


class PriceTableIncomplete(PriceTableError):
    """A model has a missing price, so it cannot be costed."""


class AliasConfigError(Exception):
    """The alias file is malformed or a referenced setting is missing."""


class ServerToolNotAllowed(AliasConfigError):
    """An alias asks for a provider-side tool or MCP server."""


class AliasUnknown(KeyError):
    """No alias of that name exists."""


class InvalidUsage(ValueError):
    """A token or byte count is negative, not an integer, or a bool."""


class TierBoundError(PriceTableError):
    """A base-tier bound was asked for a request that could be billed at the upper tier."""


def round_up_micro(amount: Decimal) -> Decimal:
    """Round up to six decimals (the database's NUMERIC(14,6)); never rounds down."""
    with localcontext(_ROUND_UP):
        return amount.quantize(_MICRO, rounding=ROUND_CEILING)


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidUsage(f"{name} must be an integer, not {type(value).__name__}")
    if value < 0:
        raise InvalidUsage(f"{name} must not be negative")
    return value


def _per_mtok(tokens: int, price: Decimal) -> Decimal:
    """tokens times a per-million price; call only inside the module's exact context."""
    return (Decimal(tokens) * price).scaleb(-6)  # exact: dividing by 1,000,000


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_read_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "input_tokens",
            "output_tokens",
            "cache_write_5m_tokens",
            "cache_write_1h_tokens",
            "cache_read_tokens",
        ):
            _count(getattr(self, name), name)

    @property
    def prompt_tokens(self) -> int:
        """Every input-side token; this count decides the price tier."""
        return (
            self.input_tokens
            + self.cache_write_5m_tokens
            + self.cache_write_1h_tokens
            + self.cache_read_tokens
        )


_PRICE_FIELDS = (
    "input_per_mtok",
    "output_per_mtok",
    "cache_write_5m_per_mtok",
    "cache_write_1h_per_mtok",
    "cache_read_per_mtok",
)


@dataclass(frozen=True)
class PriceSet:
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cache_write_5m_per_mtok: Decimal
    cache_write_1h_per_mtok: Decimal
    cache_read_per_mtok: Decimal

    def __post_init__(self) -> None:
        for name in _PRICE_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite():
                raise PriceTableError(f"{name} must be a finite Decimal")
            if value <= 0:
                raise PriceTableError(f"{name} must be greater than zero")
            try:
                check_money_digits(value)
            except ValueError as exc:
                raise PriceTableError(f"{name}: {exc}") from exc


@dataclass(frozen=True)
class ModelPrice:
    """A complete set of prices for one model, with an optional tier.

    The threshold and the upper set are both present or both absent, and an upper price
    is never below the same base price.
    """

    base: PriceSet
    tier_threshold_tokens: int | None = None
    upper: PriceSet | None = None

    def __post_init__(self) -> None:
        if (self.tier_threshold_tokens is None) != (self.upper is None):
            raise PriceTableError("a tier needs both a threshold and an upper set")
        if self.tier_threshold_tokens is not None:
            t = self.tier_threshold_tokens
            if isinstance(t, bool) or not isinstance(t, int) or t <= 0:
                raise PriceTableError("the tier threshold must be a positive integer")
        if self.upper is not None:
            for name in _PRICE_FIELDS:
                if getattr(self.upper, name) < getattr(self.base, name):
                    raise PriceTableError(f"upper {name} is below the base price")

    def price_set_for(self, prompt_tokens: int) -> tuple[Tier, PriceSet]:
        """The one set that prices a whole request: upper only when over the threshold."""
        if (
            self.tier_threshold_tokens is not None
            and self.upper is not None
            and prompt_tokens > self.tier_threshold_tokens
        ):
            return "upper", self.upper
        return "base", self.base


def _money(value: object) -> Decimal:
    try:
        return to_money(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from None


Price = Annotated[Decimal | None, BeforeValidator(lambda v: None if v is None else _money(v))]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _RawSet(_Strict):
    input: Price
    output: Price
    cache_write_5m: Price
    cache_write_1h: Price
    cache_read: Price

    def build(self) -> PriceSet | None:
        values = list(self.model_dump().values())
        if any(v is None for v in values):
            return None
        return PriceSet(*values)


class _RawModel(_Strict):
    base: _RawSet
    tier_threshold_tokens: Annotated[int, Field(gt=0, strict=True)] | None = None
    upper: _RawSet | None = None


class _RawTable(_Strict):
    version: str
    source_url: str
    retrieved_on: date
    verified_on: date
    batch_multiplier: Annotated[Decimal, BeforeValidator(_money)]
    models: dict[str, _RawModel]


@dataclass(frozen=True)
class PriceTable:
    """Prices by model. `models` holds only complete models, read-only; a model with any
    null price is listed in `incomplete` and cannot be costed."""

    version: str
    source_url: str
    retrieved_on: date
    verified_on: date
    batch_multiplier: Decimal
    models: Mapping[str, ModelPrice] = field(default_factory=dict)
    incomplete: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        m = self.batch_multiplier
        if not isinstance(m, Decimal) or not m.is_finite():
            raise PriceTableError("batch_multiplier must be a finite Decimal")
        try:
            check_money_digits(m)
        except ValueError as exc:
            raise PriceTableError(f"batch_multiplier: {exc}") from exc
        if not 0 < m <= 1:
            raise PriceTableError("batch_multiplier must be above 0 and at most 1")
        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))
        object.__setattr__(self, "incomplete", frozenset(self.incomplete))

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> PriceTable:
        try:
            raw = _RawTable.model_validate(dict(doc))
            models: dict[str, ModelPrice] = {}
            incomplete: set[str] = set()
            for name, m in raw.models.items():
                if (m.tier_threshold_tokens is None) != (m.upper is None):
                    raise PriceTableError(f"{name}: a tier needs both a threshold and an upper set")
                base = m.base.build()
                upper = m.upper.build() if m.upper else None
                if base is None or (m.upper is not None and upper is None):
                    incomplete.add(name)
                    continue
                try:
                    models[name] = ModelPrice(base, m.tier_threshold_tokens, upper)
                except PriceTableError as exc:
                    raise PriceTableError(f"{name}: {exc}") from exc
            return cls(
                raw.version,
                raw.source_url,
                raw.retrieved_on,
                raw.verified_on,
                raw.batch_multiplier,
                models,
                frozenset(incomplete),
            )
        except PriceTableError:
            raise
        except (ValidationError, ValueError) as exc:
            raise PriceTableError(f"invalid price table: {exc}") from exc

    def _model(self, model: str) -> ModelPrice:
        if model in self.incomplete:
            raise PriceTableIncomplete(f"prices for {model!r} are incomplete")
        try:
            return self.models[model]
        except KeyError:
            raise PriceTableError(f"no prices for model {model!r}") from None

    def is_complete(self, model: str) -> bool:
        return model in self.models

    def cost(self, model: str, usage: Usage, *, batch: bool) -> tuple[Decimal, Tier]:
        """Exact cost of one request and the tier that priced it; no rounding."""
        tier, p = self._model(model).price_set_for(usage.prompt_tokens)
        with localcontext(_EXACT):
            mult = self.batch_multiplier if batch else Decimal(1)
            total = (
                _per_mtok(usage.input_tokens, p.input_per_mtok) * mult
                + _per_mtok(usage.output_tokens, p.output_per_mtok) * mult
                + _per_mtok(usage.cache_write_5m_tokens, p.cache_write_5m_per_mtok)
                + _per_mtok(usage.cache_write_1h_tokens, p.cache_write_1h_per_mtok)
                + _per_mtok(usage.cache_read_tokens, p.cache_read_per_mtok)
            )
        return total, tier

    def worst_case(
        self,
        model: str,
        input_bytes: int,
        max_tokens: int,
        *,
        batch: bool,
        input_rate: InputRate,
        tier: Tier,
        counted_prompt_tokens: int | None = None,
    ) -> Decimal:
        """Upper bound on a request's cost, exact and unrounded.

        Every input-side token is priced at the chosen rate. The number of input-side
        tokens is `counted_prompt_tokens` (a count from the provider) when given,
        otherwise `input_bytes` (a token is at least one byte). The caller decides the
        tier, but `tier="base"` on a model with a tier threshold is refused with
        `TierBoundError` unless that number is at or below the threshold, because a
        larger request could be billed at the upper tier and exceed the bound.
        """
        if input_rate not in _INPUT_RATES:
            raise ValueError(f"input_rate must be one of {_INPUT_RATES}, not {input_rate!r}")
        if tier not in _TIERS:
            raise ValueError(f"tier must be one of {_TIERS}, not {tier!r}")
        _count(input_bytes, "input_bytes")
        _count(max_tokens, "max_tokens")
        if counted_prompt_tokens is not None:
            _count(counted_prompt_tokens, "counted_prompt_tokens")
        input_side = input_bytes if counted_prompt_tokens is None else counted_prompt_tokens
        price = self._model(model)
        if tier == "upper":
            if price.upper is None:
                raise PriceTableError(f"{model!r} has no upper tier")
            p = price.upper
        else:
            p = price.base
            if price.tier_threshold_tokens is not None and input_side > price.tier_threshold_tokens:
                raise TierBoundError(
                    f"{model!r}: {input_side} input tokens may be billed at the upper tier"
                )
        with localcontext(_EXACT):
            mult = self.batch_multiplier if batch else Decimal(1)
            if input_rate == "max_input_side":
                rate = max(
                    p.input_per_mtok * mult,
                    p.cache_write_5m_per_mtok,
                    p.cache_write_1h_per_mtok,
                    p.cache_read_per_mtok,
                )
            elif input_rate == "cache_write_5m":
                rate = p.cache_write_5m_per_mtok
            else:  # "input"; every other value was refused above
                rate = p.input_per_mtok * mult
            return _per_mtok(input_side, rate) + _per_mtok(max_tokens, p.output_per_mtok * mult)


def load_price_table(path: Path) -> PriceTable:
    try:
        doc = load_yaml_file(path)
    except Exception as exc:  # unreadable file, bad YAML or a repeated key
        raise PriceTableError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(doc, dict):
        raise PriceTableError("a price file must be a mapping")
    return PriceTable.from_document(doc)


# ---------------------------------------------------------------- aliases

_FORBIDDEN_PARAMS = ("tools", "mcp_servers")
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


# Aliases that may forward a caller's own model name to the provider (passthrough).
_PASSTHROUGH_ALIASES = frozenset({"fix-cheap", "fix-strong"})


def _freeze(value: Any) -> Any:
    """A read-only deep copy: mappings become read-only views, lists become tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(v) for v in value)
    return value


def _contains_env_reference(value: Any) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, Mapping):
        return any(
            _contains_env_reference(k) or _contains_env_reference(v) for k, v in value.items()
        )
    if isinstance(value, list | tuple):
        return any(_contains_env_reference(v) for v in value)
    return False


@dataclass(frozen=True)
class AliasTarget:
    """One alias. `paid` is derived from the provider: only `anthropic` costs money."""

    alias: str
    provider: Literal["anthropic", "llamacpp", "fake"]
    model: str
    base_url: str | None
    enabled: bool
    paid: bool
    passthrough_allowed: bool
    params: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", _freeze(self.params))


@dataclass(frozen=True)
class AliasTable:
    version: str
    targets: Mapping[str, AliasTarget]

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", MappingProxyType(dict(self.targets)))

    def resolve(self, alias: str) -> AliasTarget:
        try:
            return self.targets[alias]
        except KeyError:
            raise AliasUnknown(alias) from None


class _RawAlias(_Strict):
    provider: Literal["anthropic", "llamacpp", "fake"]
    model: str
    base_url: str | None = None
    enabled: bool = True
    paid: bool | None = None
    passthrough_allowed: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class _RawAliases(_Strict):
    version: str
    aliases: dict[str, _RawAlias]


def _substitute(value: str | None, env: Mapping[str, str]) -> str | None:
    if value is None:
        return None

    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if not env.get(name):
            raise AliasConfigError(f"setting {name} is not set")
        return env[name]

    return _ENV_REF.sub(repl, value)


def _check_alias(name: str, a: _RawAlias) -> bool:
    """Validate one alias against the rules for its provider; returns whether it is paid."""
    if any(key in a.params for key in _FORBIDDEN_PARAMS):
        raise ServerToolNotAllowed(f"alias {name!r} asks for a server tool")
    paid = a.provider == "anthropic"
    if a.paid is not None and a.paid != paid:
        raise AliasConfigError(f"alias {name!r}: paid must be {paid} for provider {a.provider}")
    if a.provider != "llamacpp":
        if a.provider == "anthropic" and "base_url" in a.model_fields_set:
            raise AliasConfigError(f"alias {name!r}: an anthropic alias may not set base_url")
        if _contains_env_reference(a.model_dump()):
            raise AliasConfigError(
                f"alias {name!r}: ${{...}} references are allowed only on local aliases"
            )
    if a.passthrough_allowed and not (paid and name in _PASSTHROUGH_ALIASES):
        raise AliasConfigError(f"alias {name!r}: passthrough is not allowed on this alias")
    return paid


def load_alias_table(path: Path, env: Mapping[str, str] | None = None) -> AliasTable:
    """Load aliases, filling `${NAME}` references from env (default: the process environment).

    A disabled alias keeps its references unresolved, so it needs no settings.
    """
    env = os.environ if env is None else env
    try:
        raw = _RawAliases.model_validate(load_yaml_file(path))
    except (OSError, yaml.YAMLError, ValueError) as exc:  # includes pydantic's ValidationError
        raise AliasConfigError(f"invalid alias file {path.name}: {exc}") from exc
    targets: dict[str, AliasTarget] = {}
    for name, a in raw.aliases.items():
        paid = _check_alias(name, a)
        model, base_url = a.model, a.base_url
        if a.enabled:
            model = _substitute(model, env) or model
            base_url = _substitute(base_url, env)
        targets[name] = AliasTarget(
            name, a.provider, model, base_url, a.enabled, paid, a.passthrough_allowed, a.params
        )
    return AliasTable(raw.version, targets)
