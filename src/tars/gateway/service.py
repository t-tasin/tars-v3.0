"""The model gateway: the one place a model is called and a call is paid for.

The sequence for a paid call, and the state each step leaves behind:

 1. refuse what can be refused for free (alias, purpose, request shape, prices, size tier,
    cost ceiling): nothing is written;
 2. reserve the worst-case cost in the ledger (one committed transaction);
 3. call the provider inside a model span: nothing is written;
 4. check the usage the provider reports and compute the exact cost;
 5. validate the output against the schema, if there is one;
 6. record the `llm_calls` row (committed) carrying the reservation id;
 7. settle the reservation at the exact cost (committed);
 8. publish `llm.call_recorded`.

A paid provider is never called without a reservation from step 2. If the provider fails
and certainly billed nothing, the reservation is released. If billing is unknown (a timeout,
a cancellation, a reply whose usage cannot be trusted), the reservation is left open at its
worst-case amount, where it keeps counting against the budget until the orphan sweep marks it
and an operator settles it. A schema failure retries once, and the retry is reserved, called
and settled like any other paid call.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Coroutine, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any
from uuid import UUID

from opentelemetry.trace import Tracer
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeout

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.core.models import PromptVersionRow
from tars.core.yamlio import EXACT_CONTEXT
from tars.gateway import errors as gerr
from tars.gateway.config import (
    AliasTable,
    AliasTarget,
    InvalidUsage,
    PriceTable,
    PriceTableError,
    Tier,
    Usage,
    round_up_micro,
)
from tars.gateway.config import AliasUnknown as ConfigAliasUnknown
from tars.gateway.policy import SERVICE_NAME
from tars.gateway.providers.base import (
    Provider,
    ProviderRequest,
    ProviderResult,
    allowed_params,
    input_byte_bound,
    provider_key,
)
from tars.gateway.providers.llamacpp import check_local_url
from tars.gateway.schema_check import build_validator, check_output
from tars.gateway.schemas import EmbedRequest, EmbedResponse, GatewayRequest, GatewayResponse
from tars.ledger.budget import UnknownPurpose
from tars.ledger.errors import (
    BudgetExhausted,
    CycleChanged,
    HardStopReached,
    InvalidAmount,
    LedgerError,
    NoCurrentCycle,
    RunIdRequired,
)
from tars.ledger.recorder import LlmCallRecord, record_call
from tars.ledger.reservations import Ledger, Reservation
from tars.tracing.current import current_trace_id, ensure_trace_id
from tars.tracing.genai import set_cost, set_usage, start_model_span

log = get_logger(__name__)

_RETRYABLE_SQLSTATES = frozenset({"40P01", "40001"})  # deadlock, serialization failure
_SETTLE_ATTEMPTS = 3
_RECORD_ATTEMPTS = 2
_REFUSALS = (
    gerr.GatewayError,
    gerr.BudgetExhausted,
    gerr.HardStopReached,
    gerr.NoCurrentCycle,
    gerr.RunIdRequired,
)
_MAX_SCHEMA_ERRORS = 10
_SAFE_KEY = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


class _BadResult(Exception):
    """The provider replied, but with something the gateway will not trust."""


class _CostFailed(Exception):
    """The exact cost could not be computed from the reported usage."""


@dataclass(frozen=True)
class _Ctx:
    """What one call or embedding is about, fixed for all of its attempts."""

    target: AliasTarget
    provider: Provider
    line: str
    trace_id: str
    purpose: str
    run_id: UUID | None
    alias: str
    prompt_hash: str | None = None
    escalated_from: UUID | None = None
    allow_upper_tier: bool = False
    service: str | None = None


@dataclass(frozen=True)
class _Attempt:
    call_id: UUID
    result: ProviderResult
    usage: Usage
    usd: Decimal
    output: dict[str, Any] | None
    errors: list[str]


def prompt_digest(purpose: str, text: str) -> str:
    """SHA-256 (hex) of the UTF-8 purpose's length as 8 bytes big-endian, then the purpose
    bytes, then the text bytes. The length fixes where the purpose ends, so no two different
    (purpose, text) pairs give the same input."""
    purpose_bytes = purpose.encode("utf-8")
    text_bytes = text.encode("utf-8")
    return hashlib.sha256(
        len(purpose_bytes).to_bytes(8, "big") + purpose_bytes + text_bytes
    ).hexdigest()


def _purpose_covers(registered: str, used: str) -> bool:
    """Whether a prompt registered for `registered` may be used by a call for `used`."""
    return used == registered or (registered.endswith(".") and used.startswith(registered))


def _sqlstate(exc: DBAPIError) -> str | None:
    orig = exc.orig
    for candidate in (orig, getattr(orig, "__cause__", None)):
        code = getattr(candidate, "sqlstate", None)
        if isinstance(code, str):
            return code
    return None


@contextmanager
def _ledger_errors() -> Iterator[None]:
    """Turn what the ledger and the database raise into typed gateway errors. The ledger's
    budget refusals are typed already and pass through."""
    try:
        yield
    except (BudgetExhausted, HardStopReached, NoCurrentCycle, RunIdRequired):
        raise
    except CycleChanged:
        raise gerr.LedgerBusy from None
    except InvalidAmount:
        raise gerr.InvalidRequest("invalid_amount") from None
    except LedgerError:
        raise gerr.GatewayInternalError from None
    except gerr.GatewayError:
        raise
    except DBAPIError as exc:
        if _sqlstate(exc) in _RETRYABLE_SQLSTATES:
            raise gerr.LedgerBusy from None
        raise gerr.LedgerUnavailable from None
    except (SQLAlchemyTimeout, TimeoutError):  # no connection from the pool in time
        raise gerr.LedgerBusy from None
    except (SQLAlchemyError, OSError):
        raise gerr.LedgerUnavailable from None
    except Exception:  # whatever else the ledger raised: never raw
        raise gerr.GatewayInternalError from None


class Gateway:
    def __init__(
        self,
        aliases: AliasTable,
        prices: PriceTable,
        ledger: Ledger,
        db: Database,
        bus: EventBus,
        providers: Mapping[str, Provider],
        tracer: Tracer,
    ) -> None:
        self._aliases = aliases
        self._prices = prices
        self._ledger = ledger
        self._db = db
        self._bus = bus
        self._providers = dict(providers)
        self._tracer = tracer
        self._params: dict[str, dict[str, Any]] = {}
        self._background: set[asyncio.Task[Any]] = set()
        for name, target in aliases.targets.items():
            # every alias is checked, enabled or not, so a bad one fails at construction
            self._params[name] = allowed_params(target)
            if target.provider == "anthropic" and not target.paid:
                raise gerr.GatewayConfigError(f"alias {name!r}: a paid provider must be paid")
            if target.provider == "llamacpp" and target.base_url is not None:
                check_local_url(target.base_url)
            if target.enabled and provider_key(target) not in self._providers:
                raise gerr.GatewayConfigError(f"alias {name!r}: no provider is configured for it")

    async def aclose(self) -> None:
        """Wait for reservations still being made and for releases scheduled after a
        cancellation, so none is left half done at shutdown."""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    # ------------------------------------------------------------------ prompts

    async def register_prompt(self, purpose: str, text: str) -> str:
        """Store a prompt and return its hash (see `prompt_digest`). The purpose is part of the
        prompt's identity: the same text under two purposes is two prompts. Registering the
        same purpose and text again changes nothing and returns the same hash."""
        self._line_for(purpose)
        try:
            digest = prompt_digest(purpose, text)
        except UnicodeEncodeError:
            raise gerr.InvalidRequest("prompt_not_utf8") from None
        if "\x00" in text:
            raise gerr.InvalidRequest("prompt_has_nul")
        with _ledger_errors():
            async with self._db.session() as session:
                await session.execute(
                    insert(PromptVersionRow)
                    .values(hash=digest, purpose=purpose, text=text)
                    .on_conflict_do_nothing(index_elements=["hash"])
                )
                await session.commit()
        return digest

    async def _load_prompt(self, prompt_hash: str | None, purpose: str) -> str | None:
        """The stored prompt with this hash, if it was registered for this purpose: the same
        purpose exactly, or a purpose ending in a dot that `purpose` starts with (the rule
        the budget uses for its purpose keys). A prompt registered for another purpose is
        reported exactly as one that does not exist, after the same single lookup."""
        if prompt_hash is None:
            return None
        with _ledger_errors():
            async with self._db.session() as session:
                found = (
                    await session.execute(
                        select(PromptVersionRow.purpose, PromptVersionRow.text).where(
                            PromptVersionRow.hash == prompt_hash
                        )
                    )
                ).one_or_none()
        if found is None or not _purpose_covers(found[0], purpose):
            raise gerr.PromptNotFound(prompt_hash)
        return found[1]

    # ------------------------------------------------------------------ checks

    @staticmethod
    def _check_service(service: str | None) -> None:
        if service is not None and not SERVICE_NAME.fullmatch(service):
            raise gerr.InvalidRequest("service")

    def _line_for(self, purpose: str) -> str:
        try:
            return self._ledger.budget.line_for_purpose(purpose)
        except UnknownPurpose:
            raise gerr.PurposeUnknown(purpose) from None

    def _resolve(self, alias: str) -> AliasTarget:
        try:
            target = self._aliases.resolve(alias)
        except ConfigAliasUnknown:
            raise gerr.AliasUnknown(alias) from None
        if not target.enabled:
            raise gerr.AliasDisabled(alias)
        return target

    @staticmethod
    def _check_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Plain text messages from the user or the assistant, nothing else: a content block
        or an extra key could carry a tool or a provider-side feature."""
        out: list[dict[str, Any]] = []
        for message in messages:
            if set(message) != {"role", "content"}:
                raise gerr.InvalidRequest("message_shape")
            role, content = message["role"], message["content"]
            if role not in ("user", "assistant") or not isinstance(content, str):
                raise gerr.InvalidRequest("message_shape")
            try:
                content.encode("utf-8")
            except UnicodeEncodeError:
                raise gerr.InvalidRequest("message_not_utf8") from None
            out.append({"role": role, "content": content})
        return out

    # ------------------------------------------------------------------ call

    async def call(self, req: GatewayRequest, *, service: str | None = None) -> GatewayResponse:
        with (
            ensure_trace_id(),
            self._tracer.start_as_current_span("gateway call") as span,
        ):
            self._check_service(service)
            target = self._resolve(req.alias)
            line = self._line_for(req.purpose)
            span.set_attribute("tars.purpose", req.purpose)  # only a validated purpose
            if req.tools:
                raise gerr.ServerToolsNotAllowed
            if req.batch:
                raise gerr.InvalidRequest("batch_not_supported")
            messages = self._check_messages(req.messages)
            validator = build_validator(req.output_schema)
            system = await self._load_prompt(req.system_prompt_hash, req.purpose)
            if target.paid and not self._prices.is_complete(target.model):
                raise gerr.PriceTableIncomplete(target.model)
            ctx = _Ctx(
                target,
                self._providers[provider_key(target)],
                line,
                current_trace_id(),
                req.purpose,
                req.run_id,
                req.alias,
                req.system_prompt_hash,
                req.escalated_from,
                req.allow_upper_tier,
                service,
            )

            spent = Decimal(0)
            errors: list[str] = []
            for attempt in (1, 2):
                preq = ProviderRequest(
                    model=target.model,
                    system=system,
                    messages=messages,
                    output_schema=req.output_schema,
                    max_tokens=req.max_tokens,
                    cache_policy=req.cache_policy,
                    params=self._params[req.alias],
                )
                with localcontext(EXACT_CONTEXT):
                    ceiling = req.max_cost_usd - spent
                try:
                    done = await self._attempt(ctx, preq, ceiling, validator, last=attempt == 2)
                except (gerr.ProviderError, gerr.GatewayInternalError):
                    raise  # what happened to the provider call is what the caller is told
                except _REFUSALS as exc:
                    if attempt == 1:
                        raise
                    # The retry was refused before any call (cost ceiling, size tier, token
                    # count, budget, ledger): the caller is told what its first attempt
                    # implied, that the output failed the schema, with the refusal as cause.
                    raise gerr.SchemaValidationFailed(1, errors) from exc
                if not done.errors:
                    return GatewayResponse(
                        call_id=done.call_id,
                        output=done.output,
                        text=None if validator is not None else done.result.text,
                        usage=done.usage,
                        usd=round_up_micro(done.usd),
                        model=target.model,
                        trace_id=ctx.trace_id,
                    )
                errors = done.errors
                if attempt == 2:
                    raise gerr.SchemaValidationFailed(2, errors)
                with localcontext(EXACT_CONTEXT):
                    spent += done.usd
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": "Your previous reply did not match the required JSON schema ("
                        + "; ".join(errors)
                        + "). Reply again with only JSON that matches the schema.",
                    },
                ]
            raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ one provider attempt

    async def _attempt(
        self,
        c: _Ctx,
        preq: ProviderRequest,
        ceiling: Decimal,
        validator: Any,
        *,
        last: bool,
    ) -> _Attempt:
        target = c.target
        reservation: Reservation | None = None
        if target.paid:
            worst = await self._worst_case(c, preq)
            if worst > ceiling:
                raise gerr.CostCeilingExceeded(worst, ceiling)
            reservation = await self._reserve(c, worst)
        # From here on a paid call has a reservation, and only the code below may end it.
        if (reservation is not None) != target.paid:  # a paid call is never made unreserved
            raise gerr.GatewayInternalError

        try:
            with start_model_span(
                self._tracer,
                operation="chat",
                provider=target.provider,
                model=target.model,
                purpose=c.purpose,
                run_id=c.run_id,
            ) as span:
                result = await c.provider.complete(preq)
                usage = self._trusted_usage(result)
                usd, tier = self._cost(c, usage)
                set_usage(
                    span,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_5m_tokens + usage.cache_write_1h_tokens,
                )
                set_cost(span, usd=usd, price_tier=tier)
        except asyncio.CancelledError:
            # The provider may have been reached and may bill: keep the reservation open.
            if reservation is not None:
                log.warning("gateway.cancelled_reservation_open", reservation=str(reservation.id))
            raise
        except Exception as exc:
            raise await self._failed(c, exc, reservation) from None

        # The provider answered and its usage is trusted: from here the call is always
        # recorded and its reservation always settled, even if this caller is cancelled, so
        # the rest runs as its own task that the caller's cancellation cannot interrupt.
        done = self._spawn(
            self._finish(c, preq, validator, last, result, usage, usd, tier, reservation)
        )
        return await asyncio.shield(done)

    async def _finish(
        self,
        c: _Ctx,
        preq: ProviderRequest,
        validator: Any,
        last: bool,
        result: ProviderResult,
        usage: Usage,
        usd: Decimal,
        tier: str,
        reservation: Reservation | None,
    ) -> _Attempt:
        """Check the output, record the call, settle, announce: each exactly once, in this
        order, whatever the check does. `_record`, `_settle` and `_announce` do not raise, so
        a failure in the check is the only thing left to raise, after the money is accounted."""
        output: dict[str, Any] | None = None
        errors: list[str] = []
        failure: gerr.GatewayError | None = None
        try:
            if validator is not None:
                output, errors = check_output(validator, result.text, preq.max_tokens)
            status = "ok" if not errors else ("schema_failed" if last else "schema_invalid")
        except Exception as exc:  # never raw: recorded by type, surfaced as the typed error
            log.error("gateway.output_check_failed", error=describe_error(exc))
            status, failure = "validation_error", gerr.GatewayInternalError()
        call_id, recorded = await self._record(
            c, status, result=result, usage=usage, usd=usd, tier=tier, reservation=reservation
        )
        if reservation is not None:
            await self._settle(reservation, usd)
        if recorded is not None:
            await self._announce(c, call_id, status, usage, usd, tier, reservation)
        if failure is not None:
            raise failure
        if recorded is None:
            raise gerr.GatewayInternalError  # the paid call is settled, but its row is lost
        return _Attempt(call_id, result, usage, usd, output, errors)

    # ------------------------------------------------------------------ pricing

    async def _worst_case(self, c: _Ctx, preq: ProviderRequest) -> Decimal:
        """The most this request can cost, at the size tier it can be billed at."""
        model = c.target.model
        threshold = self._prices.models[model].tier_threshold_tokens
        bound = input_byte_bound(preq)
        tier: Tier = "base"
        counted: int | None = None
        # A token is at least one byte: a request within `threshold` bytes is within it in
        # tokens. Only a larger one needs the provider's own count to decide.
        if threshold is not None and bound > threshold:
            try:
                counted = await c.provider.count_tokens(preq)
                if isinstance(counted, bool) or not isinstance(counted, int) or counted < 0:
                    raise _BadResult
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise gerr.TokenCountFailed(
                    model,
                    describe_error(exc),
                    retryable=isinstance(exc, gerr.GatewayError) and exc.retryable,
                ) from None
            if counted > threshold:
                if not c.allow_upper_tier:
                    raise gerr.UpperTierNotAllowed(model, counted, threshold)
                tier, counted = "upper", None  # priced on the byte bound, which is never lower
        rate = "max_input_side" if preq.cache_policy == "stable_prefix" else "input"
        try:
            return self._prices.worst_case(
                model,
                bound,
                preq.max_tokens,
                batch=False,
                input_rate=rate,
                tier=tier,
                counted_prompt_tokens=counted,
            )
        except PriceTableError:
            raise gerr.GatewayInternalError from None

    def _trusted_usage(self, result: ProviderResult) -> Usage:
        """The reported usage, rebuilt through `Usage` so that anything but exact, non-negative
        integers is refused."""
        try:
            u = result.usage
            return Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_write_5m_tokens=u.cache_write_5m_tokens,
                cache_write_1h_tokens=u.cache_write_1h_tokens,
                cache_read_tokens=u.cache_read_tokens,
            )
        except (InvalidUsage, AttributeError, TypeError):
            raise _BadResult from None

    def _cost(self, c: _Ctx, usage: Usage) -> tuple[Decimal, str]:
        if not c.target.paid:
            return Decimal(0), "base"
        try:
            return self._prices.cost(c.target.model, usage, batch=False)
        except (PriceTableError, ArithmeticError):
            raise _CostFailed from None

    # ------------------------------------------------------------------ the ledger

    async def _reserve(self, c: _Ctx, worst: Decimal) -> Reservation:
        """Reserve; if the caller is cancelled meanwhile, the reservation that may still
        commit is released as soon as it exists, because nobody would hold its id."""

        async def go() -> Reservation:
            with _ledger_errors():
                return await self._ledger.reserve(
                    purpose=c.purpose, run_id=c.run_id, amount_usd=worst
                )

        task = self._spawn(go())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._release_late)
            raise

    def _release_late(self, task: asyncio.Task[Reservation]) -> None:
        if task.cancelled() or task.exception() is not None:
            return
        self._spawn(self._release(task.result()))

    def _spawn[T](self, coro: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Run `coro` as a task the gateway keeps track of, so `aclose` waits for it."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _release(self, reservation: Reservation) -> None:
        try:
            await self._ledger.release(reservation.id)
        except Exception as exc:  # it then stays open and the orphan sweep finds it
            log.error(
                "gateway.release_failed", reservation=str(reservation.id), error=describe_error(exc)
            )

    async def _settle(self, reservation: Reservation, usd: Decimal) -> None:
        """Settle at the exact cost. The money is spent, so a failure here never fails the
        call: the reservation stays open (still counted at its larger amount) and is logged."""
        for attempt in range(_SETTLE_ATTEMPTS):
            try:
                await asyncio.shield(self._ledger.settle(reservation.id, usd))
                return
            except DBAPIError as exc:
                if _sqlstate(exc) in _RETRYABLE_SQLSTATES and attempt + 1 < _SETTLE_ATTEMPTS:
                    continue
                error = describe_error(exc)
            except Exception as exc:
                error = describe_error(exc)
            log.error("gateway.settle_failed", reservation=str(reservation.id), error=error)
            return

    # ------------------------------------------------------------------ records and events

    async def _failed(
        self, c: _Ctx, exc: Exception, reservation: Reservation | None
    ) -> gerr.GatewayError:
        """Decide what a failed provider call leaves behind; returns the error to raise."""
        error: gerr.GatewayError
        released = False
        status = "provider_error"
        if isinstance(exc, gerr.ProviderError):
            error = exc
            released = exc.not_billed
        elif isinstance(exc, _CostFailed):
            error, status = gerr.GatewayInternalError(), "cost_error"
        elif isinstance(exc, _BadResult):
            error, status = gerr.ProviderError(retryable=False), "usage_invalid"
        else:
            error = gerr.ProviderError(retryable=False)
        if reservation is not None:
            if released:
                await asyncio.shield(self._spawn(self._release(reservation)))
            else:
                # billing unknown: the money stays reserved and counted until it is settled
                status = status if status != "provider_error" else "provider_uncertain"
                log.warning("gateway.reservation_left_open", reservation=str(reservation.id))
        call_id, recorded = await self._record(c, status, reservation=reservation)
        if recorded is not None:
            await self._announce(c, call_id, status, None, Decimal(0), "base", reservation)
        return error

    async def _record(
        self,
        c: _Ctx,
        status: str,
        *,
        result: ProviderResult | None = None,
        usage: Usage | None = None,
        usd: Decimal = Decimal(0),
        tier: str = "base",
        reservation: Reservation | None = None,
    ) -> tuple[UUID, LlmCallRecord | None]:
        """Insert the call's row. Never raises: a lost row is logged and returned as None."""
        row = LlmCallRecord(
            purpose=c.purpose,
            provider=c.target.provider,
            model=c.target.model,
            usd=usd,
            price_version=self._prices.version if c.target.paid else None,
            trace_id=c.trace_id,
            status=status,
            run_id=c.run_id,
            alias=c.alias,
            tokens_in=usage.input_tokens if usage else 0,
            tokens_out=usage.output_tokens if usage else 0,
            cache_write=usage.cache_write_5m_tokens if usage else 0,
            cache_write_1h=usage.cache_write_1h_tokens if usage else 0,
            cache_read=usage.cache_read_tokens if usage else 0,
            batch=False,
            price_tier=tier,
            latency_ms=result.latency_ms if result else None,
            ttft_ms=result.ttft_ms if result else None,
            tokens_per_second=result.tokens_per_second if result else None,
            prompt_hash=c.prompt_hash,
            reservation_id=reservation.id if reservation else None,
            escalated_from=str(c.escalated_from) if c.escalated_from else None,
            budget_line=c.line,
            service=c.service,
        )
        for attempt in range(_RECORD_ATTEMPTS):
            try:
                return await record_call(self._db, row), row
            except Exception as exc:
                log.error(
                    "gateway.call_not_recorded",
                    status=status,
                    attempt=attempt + 1,
                    error=describe_error(exc),
                )
        return UUID(int=0), None

    async def _announce(
        self,
        c: _Ctx,
        call_id: UUID,
        status: str,
        usage: Usage | None,
        usd: Decimal,
        tier: str,
        reservation: Reservation | None,
    ) -> None:
        """Publish `llm.call_recorded`: identifiers, counts, amounts and names only. A failure
        to publish never changes the outcome of a call that is already recorded."""
        payload = {
            "call_id": str(call_id),
            "purpose": c.purpose,
            "alias": c.alias,
            "provider": c.target.provider,
            "model": c.target.model,
            "status": status,
            "tokens_in": usage.input_tokens if usage else 0,
            "tokens_out": usage.output_tokens if usage else 0,
            "usd": str(round_up_micro(usd)),
            "price_tier": tier,
            "service": c.service,
        }
        if reservation is not None:
            payload["reservation_id"] = str(reservation.id)
        try:
            await self._bus.publish(
                Event(
                    type="llm.call_recorded",
                    source="gateway",
                    run_id=c.run_id,
                    payload=payload,
                    trace_id=c.trace_id,
                )
            )
        except Exception as exc:
            log.warning("gateway.event_not_published", error=describe_error(exc))

    # ------------------------------------------------------------------ embeddings

    async def embed(self, req: EmbedRequest, *, service: str | None = None) -> EmbedResponse:
        with (
            ensure_trace_id(),
            self._tracer.start_as_current_span("gateway embed") as span,
        ):
            self._check_service(service)
            target = self._resolve(req.alias)
            line = self._line_for(req.purpose)
            span.set_attribute("tars.purpose", req.purpose)
            if target.paid:
                raise gerr.InvalidRequest("paid_embeddings_not_supported")
            provider = self._providers[provider_key(target)]
            ctx = _Ctx(
                target,
                provider,
                line,
                current_trace_id(),
                req.purpose,
                req.run_id,
                req.alias,
                service=service,
            )
            try:
                with start_model_span(
                    self._tracer,
                    operation="embeddings",
                    provider=target.provider,
                    model=target.model,
                    purpose=req.purpose,
                    run_id=req.run_id,
                ) as span:
                    vectors, usage, latency_ms = await provider.embed(target.model, req.texts)
                    usage = Usage(
                        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens
                    )
                    if len(vectors) != len(req.texts):
                        raise _BadResult
                    set_usage(span, input_tokens=usage.input_tokens, output_tokens=0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = exc if isinstance(exc, gerr.ProviderError) else gerr.ProviderError(False)
                call_id, recorded = await self._record(ctx, "provider_error")
                if recorded is not None:
                    await self._announce(
                        ctx, call_id, "provider_error", None, Decimal(0), "base", None
                    )
                raise error from None
            fake_result = ProviderResult("", usage, latency_ms, None, None, target.model)
            call_id, recorded = await self._record(ctx, "ok", result=fake_result, usage=usage)
            if recorded is None:
                raise gerr.GatewayInternalError
            await self._announce(ctx, call_id, "ok", usage, Decimal(0), "base", None)
            return EmbedResponse(call_id=call_id, vectors=vectors)
