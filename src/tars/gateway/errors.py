"""Every refusal or failure a gateway caller can see is one of these typed errors.

Messages and details carry identifiers, counts and amounts only, never text from a prompt or
a completion. `retryable` says whether trying the same request again can succeed. The ledger's
own budget errors are re-exported: they are typed already and the gateway does not rewrap them.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from tars.ledger.errors import (
    BudgetExhausted,
    HardStopReached,
    NoCurrentCycle,
    RunIdRequired,
)

__all__ = [
    "AliasDisabled",
    "AliasUnknown",
    "BudgetExhausted",
    "CostCeilingExceeded",
    "GatewayConfigError",
    "GatewayError",
    "GatewayInternalError",
    "Forbidden",
    "GatewayUnavailable",
    "HardStopReached",
    "InvalidRequest",
    "LedgerBusy",
    "LedgerUnavailable",
    "NoCurrentCycle",
    "PriceTableIncomplete",
    "PromptNotFound",
    "ProviderError",
    "PurposeUnknown",
    "RunIdRequired",
    "SchemaValidationFailed",
    "ServerToolsNotAllowed",
    "TokenCountFailed",
    "Unauthenticated",
    "UpperTierNotAllowed",
    "error_body",
    "error_from_body",
]


class GatewayConfigError(ValueError):
    """The gateway was built with a configuration it refuses (not a caller-visible failure)."""


class GatewayError(Exception):
    """Base of the gateway's own errors. `code` is stable and machine-readable."""

    retryable: bool = False

    def __init__(self, code: str, *, retryable: bool | None = None) -> None:
        super().__init__(code)
        self.code = code
        if retryable is not None:
            self.retryable = retryable

    def detail(self) -> dict[str, Any]:
        return {}


class AliasUnknown(GatewayError):
    def __init__(self, alias: str) -> None:
        super().__init__("alias_unknown")
        self.alias = alias

    def detail(self) -> dict[str, Any]:
        return {"alias": self.alias}


class AliasDisabled(GatewayError):
    def __init__(self, alias: str) -> None:
        super().__init__("alias_disabled")
        self.alias = alias

    def detail(self) -> dict[str, Any]:
        return {"alias": self.alias}


class PriceTableIncomplete(GatewayError):
    """A paid model has no complete prices, so a call to it cannot be bounded."""

    def __init__(self, model: str) -> None:
        super().__init__("price_table_incomplete")
        self.model = model

    def detail(self) -> dict[str, Any]:
        return {"model": self.model}


class CostCeilingExceeded(GatewayError):
    def __init__(self, worst_case_usd: Decimal, max_cost_usd: Decimal) -> None:
        super().__init__("cost_ceiling_exceeded")
        self.worst_case_usd = worst_case_usd
        self.max_cost_usd = max_cost_usd

    def detail(self) -> dict[str, Any]:
        return {"worst_case_usd": str(self.worst_case_usd), "max_cost_usd": str(self.max_cost_usd)}


class SchemaValidationFailed(GatewayError):
    """The model's output did not match the schema after the one allowed retry. `errors` name
    the failing path and rule only, never the offending value."""

    def __init__(self, attempts: int, errors: list[str]) -> None:
        super().__init__("schema_validation_failed")
        self.attempts = attempts
        self.errors = errors

    def detail(self) -> dict[str, Any]:
        return {"attempts": self.attempts, "errors": list(self.errors)}


class ProviderError(GatewayError):
    """A model provider failed or returned something unusable.

    `not_billed` is True only when the provider certainly did not bill the request (it was
    refused before any work, or never reached). The default is "unknown", and a paid call
    whose billing is unknown keeps its reservation.
    """

    def __init__(self, retryable: bool, *, not_billed: bool = False) -> None:
        super().__init__("provider_error", retryable=retryable)
        self.not_billed = not_billed

    def detail(self) -> dict[str, Any]:
        return {"retryable": self.retryable}


class PromptNotFound(GatewayError):
    def __init__(self, prompt_hash: str) -> None:
        super().__init__("prompt_not_found")
        self.prompt_hash = prompt_hash

    def detail(self) -> dict[str, Any]:
        return {"prompt_hash": self.prompt_hash}


class UpperTierNotAllowed(GatewayError):
    def __init__(self, model: str, prompt_tokens: int, threshold_tokens: int) -> None:
        super().__init__("upper_tier_not_allowed")
        self.model = model
        self.prompt_tokens = prompt_tokens
        self.threshold_tokens = threshold_tokens

    def detail(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "threshold_tokens": self.threshold_tokens,
        }


class TokenCountFailed(GatewayError):
    """The provider could not count the prompt, so its price tier is unknown: nothing was
    reserved and no model was called."""

    def __init__(self, model: str, reason: str, *, retryable: bool = False) -> None:
        super().__init__("token_count_failed", retryable=retryable)
        self.model = model
        self.reason = reason

    def detail(self) -> dict[str, Any]:
        return {"model": self.model, "reason": self.reason}


class PurposeUnknown(GatewayError):
    def __init__(self, purpose: str) -> None:
        super().__init__("purpose_unknown")
        self.purpose = purpose

    def detail(self) -> dict[str, Any]:
        return {"purpose": self.purpose}


class ServerToolsNotAllowed(GatewayError):
    """The request carries a provider-side tool (web search and the like)."""

    def __init__(self) -> None:
        super().__init__("server_tools_not_allowed")


class InvalidRequest(GatewayError):
    """The request is malformed; `reason` is a short fixed word, never caller text."""

    def __init__(self, reason: str) -> None:
        super().__init__("invalid_request")
        self.reason = reason

    def detail(self) -> dict[str, Any]:
        return {"reason": self.reason}


class LedgerBusy(GatewayError):
    """The ledger hit a deadlock, a serialization failure or a cycle change. Nothing was
    reserved by this attempt, and trying again is sensible."""

    def __init__(self) -> None:
        super().__init__("ledger_busy", retryable=True)


class LedgerUnavailable(GatewayError):
    """The database failed in a way that does not say a retry will help."""

    def __init__(self) -> None:
        super().__init__("ledger_unavailable")


class GatewayInternalError(GatewayError):
    def __init__(self) -> None:
        super().__init__("internal_error")


class Forbidden(GatewayError):
    """The authenticated service may not do this. Says nothing about other services."""

    def __init__(self) -> None:
        super().__init__("forbidden")


class Unauthenticated(GatewayError):
    """No valid service token was presented."""

    def __init__(self) -> None:
        super().__init__("unauthenticated")


class GatewayUnavailable(GatewayError):
    """Client side only: the gateway could not be reached or answered with nonsense."""

    def __init__(self) -> None:
        super().__init__("gateway_unavailable", retryable=True)


# ---------------------------------------------------------------- wire form

HTTP_STATUS: dict[str, int] = {
    "budget_exhausted": 402,
    "hard_stop_reached": 402,
    "no_current_cycle": 402,
    "cost_ceiling_exceeded": 409,
    "upper_tier_not_allowed": 409,
    "schema_validation_failed": 422,
    "alias_unknown": 400,
    "alias_disabled": 400,
    "prompt_not_found": 400,
    "purpose_unknown": 400,
    "run_id_required": 400,
    "server_tools_not_allowed": 400,
    "invalid_request": 400,
    "token_count_failed": 503,
    "price_table_incomplete": 503,
    "ledger_busy": 503,
    "ledger_unavailable": 503,
    "provider_error": 502,
    "unauthenticated": 401,
    "forbidden": 403,
    "internal_error": 500,
}


def error_body(exc: BaseException) -> tuple[int, dict[str, Any]]:
    """The HTTP status and `{"error": {"code", "detail"}}` body for a typed error."""
    if isinstance(exc, BudgetExhausted):
        code = "budget_exhausted"
        detail: dict[str, Any] = {
            "scope": exc.scope,
            "name": exc.name,
            "needed_usd": str(exc.needed_usd),
            "available_usd": str(exc.available_usd),
        }
    elif isinstance(exc, HardStopReached):
        code = "hard_stop_reached"
        detail = {
            "cycle_start": exc.cycle_start.isoformat(),
            "effective_usd": str(exc.effective_usd),
            "hard_stop_usd": str(exc.hard_stop_usd),
        }
    elif isinstance(exc, NoCurrentCycle):
        code, detail = "no_current_cycle", {}
    elif isinstance(exc, RunIdRequired):
        code, detail = "run_id_required", {"purpose": exc.purpose}
    elif isinstance(exc, GatewayError):
        code, detail = exc.code, {**exc.detail(), "retryable": exc.retryable}
    else:
        code, detail = "internal_error", {}
    return HTTP_STATUS.get(code, 500), {"error": {"code": code, "detail": detail}}


def error_from_body(code: str, detail: dict[str, Any]) -> Exception:
    """Rebuild the typed error from a response body. A code this client does not know, or a
    detail that does not fit it, becomes a plain `GatewayError` carrying the code."""
    try:
        return _rebuild(code, detail)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return GatewayError(code if isinstance(code, str) else "internal_error")


def _rebuild(code: str, d: dict[str, Any]) -> Exception:
    retry = bool(d.get("retryable", False))
    match code:
        case "budget_exhausted":
            return BudgetExhausted(
                d["scope"], d["name"], Decimal(d["needed_usd"]), Decimal(d["available_usd"])
            )
        case "hard_stop_reached":
            return HardStopReached(
                datetime.fromisoformat(d["cycle_start"]),
                Decimal(d["effective_usd"]),
                Decimal(d["hard_stop_usd"]),
            )
        case "no_current_cycle":
            return NoCurrentCycle()
        case "run_id_required":
            return RunIdRequired(str(d["purpose"]))
        case "alias_unknown":
            return AliasUnknown(str(d["alias"]))
        case "alias_disabled":
            return AliasDisabled(str(d["alias"]))
        case "price_table_incomplete":
            return PriceTableIncomplete(str(d["model"]))
        case "cost_ceiling_exceeded":
            return CostCeilingExceeded(Decimal(d["worst_case_usd"]), Decimal(d["max_cost_usd"]))
        case "schema_validation_failed":
            return SchemaValidationFailed(int(d["attempts"]), [str(e) for e in d["errors"]])
        case "provider_error":
            return ProviderError(retry)
        case "prompt_not_found":
            return PromptNotFound(str(d["prompt_hash"]))
        case "upper_tier_not_allowed":
            return UpperTierNotAllowed(
                str(d["model"]), int(d["prompt_tokens"]), int(d["threshold_tokens"])
            )
        case "token_count_failed":
            return TokenCountFailed(str(d["model"]), str(d["reason"]), retryable=retry)
        case "purpose_unknown":
            return PurposeUnknown(str(d["purpose"]))
        case "server_tools_not_allowed":
            return ServerToolsNotAllowed()
        case "invalid_request":
            return InvalidRequest(str(d["reason"]))
        case "forbidden":
            return Forbidden()
        case "unauthenticated":
            return Unauthenticated()
        case "ledger_busy":
            return LedgerBusy()
        case "ledger_unavailable":
            return LedgerUnavailable()
        case "internal_error":
            return GatewayInternalError()
        case _:
            return GatewayError(code, retryable=retry)
