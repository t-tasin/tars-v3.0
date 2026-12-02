"""Request and response shapes of the gateway, used in process and on the wire."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from tars.core.models import Usd
from tars.gateway.config import Usage
from tars.gateway.errors import InvalidRequest
from tars.gateway.schema_check import check_schema_data

MAX_TOKENS = 128_000
MAX_TEXTS = 256
MAX_TEXT_CHARS = 100_000
MAX_PROMPT_CHARS = 200_000
MAX_MESSAGES = 2_000
MAX_TOOLS = 256


def _decimal(value: object) -> object:
    """A money amount is a Decimal or its text; a float has already lost exactness."""
    if isinstance(value, bool | float):
        raise ValueError("an amount must be a decimal string or Decimal, not a float or bool")
    return value


# The ledger keeps money as NUMERIC(14,6): eight digits before the point, six after.
AMOUNT_FRACTION_DIGITS = Usd.scale
AMOUNT_INTEGER_DIGITS = Usd.precision - Usd.scale


def _fits_the_ledger(value: Decimal) -> Decimal:
    """Refuse an amount, as written, with more digits before or after the point than the
    ledger's money column holds, so that exact arithmetic on it and on any amount the ledger
    returns can never round (an exponent counts as the digits it stands for: `1E-999` has 999
    places, `1E+8` nine digits). Not finite and negative amounts are refused before this."""
    _, digits, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    fraction = max(0, -exponent)
    integer = max(0, len(digits) + exponent)
    if fraction > AMOUNT_FRACTION_DIGITS or integer > AMOUNT_INTEGER_DIGITS:
        raise InvalidRequest("invalid_amount")
    return value


Money = Annotated[
    Decimal,
    BeforeValidator(_decimal),
    Field(ge=0, allow_inf_nan=False),
    AfterValidator(_fits_the_ledger),
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _no_more_fields_than_the_model_has(cls, data: object) -> object:
        """Refuse, as one error, a body with more fields than the model has. Each unknown
        field is otherwise its own error: 8 MiB of them is over half a million errors, made
        before the request could be refused. Within the count, unknown fields are each named
        as before."""
        if isinstance(data, dict) and len(data) > len(cls.model_fields):
            raise ValueError("more fields than the request has")
        return data


def _at_most(cap: int, reason: str) -> BeforeValidator:
    """Refuse a list longer than `cap` with `InvalidRequest(reason)`, before any item is
    checked. Left to the item checks, 8 MiB of invalid items is one error per item: about
    four million errors and over a gigabyte for one request."""

    def check(value: object) -> object:
        if isinstance(value, list) and len(value) > cap:
            raise InvalidRequest(reason)
        return value

    return BeforeValidator(check)


class GatewayRequest(_Strict):
    purpose: str = Field(min_length=1, max_length=200)
    run_id: UUID | None = None
    alias: str = Field(min_length=1, max_length=100)
    system_prompt_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    messages: Annotated[
        list[dict[str, Any]], _at_most(MAX_MESSAGES, "too_many_messages"), Field(min_length=1)
    ]
    output_schema: dict[str, Any] | None = None
    cache_policy: Literal["none", "stable_prefix"] = "none"
    batch: bool = False
    max_cost_usd: Money
    max_tokens: int = Field(ge=1, le=MAX_TOKENS, strict=True)
    escalated_from: UUID | None = None
    allow_upper_tier: bool = False
    # Provider-side tools are never allowed; the field exists so a request that carries
    # some is refused with a typed error rather than as an unknown field.
    tools: Annotated[list[dict[str, Any]], _at_most(MAX_TOOLS, "too_many_tools")] = Field(
        default_factory=list
    )

    @field_validator("output_schema")
    @classmethod
    def _schema_numbers_usable(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """A schema number the gateway cannot evaluate in bounded time (not finite, or an
        integer beyond the literal limit) is refused as the request is read, as a validation
        error. The parser accepts `NaN` and `Infinity`; `build_validator` applies the same
        rule again for in-process callers.

        The walk counts the schema's values and characters (`SchemaMeter`) and stops as soon
        as the schema is known to be beyond the size cap; that refusal is raised as the
        gateway's own `InvalidRequest("schema_too_large")`, the reason `build_validator`
        would give the same schema, so an HTTP caller sees it unchanged."""
        if value is not None:
            try:
                check_schema_data(value)
            except InvalidRequest as exc:
                if exc.reason == "schema_too_large":
                    raise
                raise ValueError(exc.reason) from None
        return value


class GatewayResponse(BaseModel):
    call_id: UUID
    output: dict[str, Any] | None
    text: str | None
    usage: Usage
    usd: Decimal
    model: str
    trace_id: str


class EmbedRequest(_Strict):
    purpose: str = Field(min_length=1, max_length=200)
    run_id: UUID | None = None
    alias: str = Field(min_length=1, max_length=100)
    texts: list[Annotated[str, Field(max_length=MAX_TEXT_CHARS)]] = Field(
        min_length=1, max_length=MAX_TEXTS
    )


class EmbedResponse(BaseModel):
    call_id: UUID
    vectors: list[list[float]]


class PromptRequest(_Strict):
    purpose: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=MAX_PROMPT_CHARS)


class PromptResponse(BaseModel):
    hash: str
