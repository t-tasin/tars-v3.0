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
import contextlib
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any
from uuid import UUID

from opentelemetry.trace import Tracer
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.logging import get_logger
from tars.core.models import PromptVersionRow
from tars.core.yamlio import EXACT_CONTEXT
from tars.gateway import errors as gerr
from tars.gateway.config import (
    AliasTable,
    AliasTarget,
    PriceTable,
    Usage,
    round_up_micro,
)
from tars.gateway.config import AliasUnknown as ConfigAliasUnknown
from tars.gateway.context import CallContext, Tasks
from tars.gateway.ledger_access import LedgerAccess, ledger_errors
from tars.gateway.policy import SERVICE_NAME
from tars.gateway.pricing import BadResult, CostFailed, Pricer
from tars.gateway.providers.base import (
    Provider,
    ProviderRequest,
    ProviderResult,
    allowed_params,
    provider_key,
)
from tars.gateway.providers.llamacpp import check_local_url
from tars.gateway.recording import Recorder
from tars.gateway.schema_check import build_validator, check_output, renderable
from tars.gateway.schemas import EmbedRequest, EmbedResponse, GatewayRequest, GatewayResponse
from tars.ledger.budget import UnknownPurpose, purpose_matches
from tars.ledger.recorder import record_call
from tars.ledger.reservations import Ledger, Reservation
from tars.tracing.current import current_trace_id, ensure_trace_id
from tars.tracing.genai import set_cost, set_usage, start_model_span

log = get_logger(__name__)

_REFUSALS = (
    gerr.GatewayError,
    gerr.BudgetExhausted,
    gerr.HardStopReached,
    gerr.NoCurrentCycle,
    gerr.RunIdRequired,
)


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
        self._budget = ledger.budget
        self._tasks = Tasks()
        self._pricer = Pricer(prices)
        self._ledger = LedgerAccess(ledger, self._tasks)
        self._db = db
        self._recorder = Recorder(
            prices, bus, lambda row, call_id: record_call(db, row, call_id=call_id)
        )
        self._providers = dict(providers)
        self._tracer = tracer
        self._params: dict[str, dict[str, Any]] = {}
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
        await self._tasks.wait()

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
        with ledger_errors():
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
        with ledger_errors():
            async with self._db.session() as session:
                found = (
                    await session.execute(
                        select(PromptVersionRow.purpose, PromptVersionRow.text).where(
                            PromptVersionRow.hash == prompt_hash
                        )
                    )
                ).one_or_none()
        if found is None or not purpose_matches(found[0], purpose):
            raise gerr.PromptNotFound(prompt_hash)
        return found[1]

    # ------------------------------------------------------------------ checks

    @staticmethod
    def _check_service(service: str | None) -> None:
        if service is not None and not SERVICE_NAME.fullmatch(service):
            raise gerr.InvalidRequest("service")

    def _line_for(self, purpose: str) -> str:
        try:
            return self._budget.line_for_purpose(purpose)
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
            # compared without reading the keys, which may be many
            if len(message) != 2 or "role" not in message or "content" not in message:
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
        """Make one model call (see the module docstring for the sequence).

        `service` names the caller and is recorded on the call's row and event. The HTTP layer
        sets it from the authenticated service; an in-process caller is trusted and its value
        is recorded as given (it must still be a valid service name).

        A failed schema check gets exactly one retry, reserved and settled like the first
        call. If the retry is refused before it is made (cost ceiling, size tier, token
        count, budget, ledger), the caller gets `SchemaValidationFailed` with the refusal as
        its cause. If the retry call itself fails, that failure (`ProviderError` or an
        internal error) is raised as itself: it says what actually went wrong.
        """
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
            ctx = CallContext(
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
                        text=None if validator is not None else renderable(done.result.text),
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
        c: CallContext,
        preq: ProviderRequest,
        ceiling: Decimal,
        validator: Any,
        *,
        last: bool,
    ) -> _Attempt:
        target = c.target
        reservation: Reservation | None = None
        if target.paid:
            worst = await self._pricer.worst_case(c, preq)
            if worst > ceiling:
                raise gerr.CostCeilingExceeded(worst, ceiling)
            reservation = await self._ledger.reserve(c, worst)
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
                usage = self._pricer.trusted_usage(result)
                usd, tier = self._pricer.cost(c, usage)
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
        done = self._tasks.spawn(
            self._finish(c, preq, validator, last, result, usage, usd, tier, reservation)
        )
        done.add_done_callback(self._log_failure)
        return await asyncio.shield(done)

    @staticmethod
    def _log_failure(task: asyncio.Task[Any]) -> None:
        """Retrieve the outcome of a task whose caller may have gone, so nothing is left
        unretrieved. A typed gateway error was logged where it arose; anything else is
        unexpected and is logged here, by type."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None and not isinstance(exc, gerr.GatewayError):
            log.error("gateway.task_failed", error=describe_error(exc))

    async def _finish(
        self,
        c: CallContext,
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
                output, errors = await asyncio.to_thread(
                    check_output, validator, result.text, preq.max_tokens
                )
            status = "ok" if not errors else ("schema_failed" if last else "schema_invalid")
        except Exception as exc:  # never raw: recorded by type, surfaced as the typed error
            log.error("gateway.output_check_failed", error=describe_error(exc))
            status, failure = "validation_error", gerr.GatewayInternalError()
        try:
            call_id, recorded = await self._recorder.record(
                c, status, result=result, usage=usage, usd=usd, tier=tier, reservation=reservation
            )
        except Exception as exc:  # `record` does not raise; settlement must not depend on that
            log.error("gateway.record_failed", error=describe_error(exc))
            call_id, recorded = UUID(int=0), None
        if reservation is not None:
            await self._ledger.settle(reservation, usd)
        if recorded is not None:
            await self._recorder.announce(c, call_id, status, usage, usd, tier, reservation)
        if failure is not None:
            raise failure
        if recorded is None:
            raise gerr.GatewayInternalError  # the paid call is settled, but its row is lost
        return _Attempt(call_id, result, usage, usd, output, errors)

    # ------------------------------------------------------------------ failures

    async def _failed(
        self, c: CallContext, exc: Exception, reservation: Reservation | None
    ) -> gerr.GatewayError:
        """Decide what a failed provider call leaves behind; returns the error to raise."""
        error: gerr.GatewayError
        released = False
        status = "provider_error"
        if isinstance(exc, gerr.ProviderError):
            error = exc
            released = exc.not_billed
        elif isinstance(exc, CostFailed):
            error, status = gerr.GatewayInternalError(), "cost_error"
        elif isinstance(exc, BadResult):
            error, status = gerr.ProviderError(retryable=False), "usage_invalid"
        else:
            error = gerr.ProviderError(retryable=False)
        if reservation is not None and not released:
            # billing unknown: the money stays reserved and counted until it is settled
            status = status if status != "provider_error" else "provider_uncertain"
            log.warning("gateway.reservation_left_open", reservation=str(reservation.id))
        # The failure row is written by a tracked task started before anything else is
        # awaited, so a cancellation (during the release or after) cannot lose it.
        record = self._tasks.spawn(self._record_failure(c, status, reservation))
        record.add_done_callback(self._log_failure)
        if reservation is not None and released:
            await self._ledger.release_shielded(reservation)
        with contextlib.suppress(Exception):  # retrieved and logged by `_log_failure`
            await asyncio.shield(record)
        return error

    async def _record_failure(
        self, c: CallContext, status: str, reservation: Reservation | None
    ) -> None:
        call_id, recorded = await self._recorder.record(c, status, reservation=reservation)
        if recorded is not None:
            await self._recorder.announce(c, call_id, status, None, Decimal(0), "base", reservation)

    # ------------------------------------------------------------------ embeddings

    async def embed(self, req: EmbedRequest, *, service: str | None = None) -> EmbedResponse:
        """Embed texts with a local alias. `service` is trusted and recorded as given, as in
        `call`."""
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
            ctx = CallContext(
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
                        raise BadResult
                    set_usage(span, input_tokens=usage.input_tokens, output_tokens=0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = exc if isinstance(exc, gerr.ProviderError) else gerr.ProviderError(False)
                call_id, recorded = await self._recorder.record(ctx, "provider_error")
                if recorded is not None:
                    await self._recorder.announce(
                        ctx, call_id, "provider_error", None, Decimal(0), "base", None
                    )
                raise error from None
            fake_result = ProviderResult("", usage, latency_ms, None, None, target.model)
            call_id, recorded = await self._recorder.record(
                ctx, "ok", result=fake_result, usage=usage
            )
            if recorded is None:
                raise gerr.GatewayInternalError
            await self._recorder.announce(ctx, call_id, "ok", usage, Decimal(0), "base", None)
            return EmbedResponse(call_id=call_id, vectors=vectors)
