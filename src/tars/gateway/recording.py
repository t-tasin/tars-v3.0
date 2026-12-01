"""The call's row and the `llm.call_recorded` event."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from decimal import Decimal
from uuid import UUID, uuid4

from tars.core.bus import EventBus
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.gateway.config import PriceTable, Usage, round_up_micro
from tars.gateway.context import CallContext
from tars.gateway.providers.base import ProviderResult
from tars.ledger.recorder import LlmCallRecord
from tars.ledger.reservations import Reservation

log = get_logger(__name__)

RECORD_ATTEMPTS = 2


class Recorder:
    def __init__(
        self,
        prices: PriceTable,
        bus: EventBus,
        insert: Callable[[LlmCallRecord, UUID], Awaitable[UUID]],
    ) -> None:
        self._prices = prices
        self._bus = bus
        self._insert = insert

    async def record(
        self,
        c: CallContext,
        status: str,
        *,
        result: ProviderResult | None = None,
        usage: Usage | None = None,
        usd: Decimal = Decimal(0),
        tier: str = "base",
        reservation: Reservation | None = None,
    ) -> tuple[UUID, LlmCallRecord | None]:
        """Insert the call's row, under one identifier for every attempt so a retry cannot add
        a second row. Never raises: a row that cannot be written is logged, announced as an
        alert, and returned as None."""
        call_id = uuid4()
        try:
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
        except Exception as exc:
            log.error("gateway.call_not_built", status=status, error=describe_error(exc))
            await self._alert_lost(c, call_id, usd, reservation)
            return call_id, None
        for attempt in range(RECORD_ATTEMPTS):
            try:
                return await self._insert(row, call_id), row
            except Exception as exc:
                log.error(
                    "gateway.call_not_recorded",
                    status=status,
                    attempt=attempt + 1,
                    error=describe_error(exc),
                )
        await self._alert_lost(c, call_id, usd, reservation)
        return call_id, None

    async def _alert_lost(
        self, c: CallContext, call_id: UUID, usd: Decimal, reservation: Reservation | None
    ) -> None:
        """Make a missing row visible: identifiers and the amount only."""
        payload = {
            "kind": "call_not_recorded",
            "call_id": str(call_id),
            "alias": c.alias,
            "model": c.target.model,
            "usd": str(round_up_micro(usd)),
            "run_id": str(c.run_id) if c.run_id else "",
            "reservation_id": str(reservation.id) if reservation else "",
        }
        try:
            await self._bus.publish(
                Event(
                    type="alert.raised",
                    source="gateway",
                    run_id=c.run_id,
                    payload=payload,
                    trace_id=c.trace_id,
                )
            )
        except Exception as exc:
            log.warning("gateway.alert_not_published", error=describe_error(exc))

    async def announce(
        self,
        c: CallContext,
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
