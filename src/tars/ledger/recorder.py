"""One `llm_calls` row per model call, with the price version that costed it."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from tars.core.db import Database
from tars.core.models import LlmCallRow
from tars.core.yamlio import check_money_digits
from tars.gateway.config import round_up_micro
from tars.ledger.errors import CallIdConflict, InvalidAmount

# The column is NOT NULL; a call that ran on local hardware has no price table to name.
LOCAL_PRICE_VERSION = "local"
_MAX_USD = Decimal("99999999.999999")


@dataclass(frozen=True)
class LlmCallRecord:
    purpose: str
    provider: str
    model: str
    usd: Decimal
    price_version: str | None  # None only for local calls, which cost nothing
    trace_id: str
    status: str
    run_id: UUID | None = None
    alias: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cache_write: int = 0
    cache_write_1h: int = 0
    cache_read: int = 0
    batch: bool = False
    price_tier: str = "base"
    latency_ms: int | None = None
    ttft_ms: int | None = None
    tokens_per_second: float | None = None
    prompt_hash: str | None = None
    reservation_id: UUID | None = None
    escalated_from: str | None = None
    budget_line: str | None = None
    service: str | None = None
    created_at: datetime | None = None


async def record_call(db: Database, row: LlmCallRecord, call_id: UUID | None = None) -> UUID:
    """Insert the call and return its id. The cost is rounded up to the column's scale.

    A caller that may retry gives the identifier itself: an insert whose id already exists is
    ignored, so a retry after a lost acknowledgement adds no second row. The existing row must
    be the same call (every value equal, the creation time only if one with a time zone is
    given), otherwise `CallIdConflict` is raised and the existing row is kept."""
    if isinstance(row.usd, bool) or not isinstance(row.usd, Decimal):
        raise InvalidAmount("a call's cost must be a Decimal")
    try:
        check_money_digits(row.usd)
    except ValueError as exc:
        raise InvalidAmount(f"a call's cost: {exc}") from None
    if row.usd < 0:
        raise InvalidAmount("a call's cost must not be negative")
    usd = round_up_micro(row.usd)
    if usd > _MAX_USD:
        raise InvalidAmount("a call's cost does not fit the database column")
    if row.price_version is None and usd != 0:
        raise InvalidAmount("a call with a cost needs a price version")
    values = {
        name: getattr(row, name)
        for name in LlmCallRecord.__dataclass_fields__
        if name not in ("usd", "price_version", "created_at")
    }
    if row.created_at is not None:
        values["created_at"] = row.created_at
    call_id = call_id or uuid4()
    values.update(usd=usd, price_version=row.price_version or LOCAL_PRICE_VERSION)
    # Compared on a retry: every value written, except a creation time without a time zone,
    # whose stored instant depends on how the connection reads it.
    compared = [n for n in values if not (n == "created_at" and values[n].tzinfo is None)]
    statement = (
        insert(LlmCallRow)
        .values(id=call_id, **values)
        .on_conflict_do_nothing(index_elements=["id"])
        .returning(LlmCallRow.id)
    )
    async with db.session() as session:
        inserted = (await session.execute(statement)).scalar_one_or_none()
        await session.commit()
        if inserted is None:  # the id exists: it must hold this very call
            names = sorted(compared)
            stored = (
                await session.execute(
                    select(*(getattr(LlmCallRow, n) for n in names)).where(LlmCallRow.id == call_id)
                )
            ).one()
            if any(
                _comparable(n, a) != _comparable(n, b)
                for n, a, b in zip(names, stored, (values[n] for n in names), strict=True)
            ):
                raise CallIdConflict(call_id)
    return call_id


def _comparable(name: str, value: object) -> object:
    """A value as the database stores it, so a stored row compares equal to the call that
    wrote it: `trace_id` is CHAR(32) (padded with blanks) and a NaN speed equals itself."""
    if name == "trace_id" and isinstance(value, str):
        return value.rstrip(" ")
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value
