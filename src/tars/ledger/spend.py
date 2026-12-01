"""How much of a cycle's credit is gone, counting every source of truth.

Effective spend is worked out per UTC day and takes the larger of the ledger's figure and
the provider's figure for each day, so it is never below either source, then adds the
money still reserved:

    effective = sum over the cycle's days of max(ledger_day, provider_day) + open_reserved

- `ledger_day`: settled amounts of every reservation that settled on that UTC date,
  whichever cycle it was reserved against (spend is by day, not by the reserving cycle).
- `provider_day`: the provider's dollar figure for that date summed over every workspace
  and model (the credit belongs to the whole organisation).
- `open_reserved`: reserved amounts still open or orphaned that (a) belong to this cycle,
  (b) were made on one of its days, or (c) when the cycle has no confirmed successor,
  belong to any earlier cycle (such a reservation can only settle on a day of this cycle's
  range). One row is counted once however many of these hold, and a reservation is open or
  settled, never both, so it is never counted twice inside one cycle's figure.

A cycle's days start at its start date. They end at the start of the next *confirmed*
cycle; until the owner confirms one, the cycle keeps counting days past its nominal end,
because spend keeps landing on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, localcontext

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from tars.core.db import Database
from tars.core.yamlio import EXACT_CONTEXT


@dataclass(frozen=True)
class CycleSpend:
    """`ledger_usd` and `provider_reconciled_usd` are plain sums over the cycle's days.
    `effective_usd` is not derived from them: it is the per-day maximum plus open
    reservations, so it can exceed both totals."""

    ledger_usd: Decimal
    provider_reconciled_usd: Decimal
    open_reserved_usd: Decimal
    effective_usd: Decimal


# One statement, so every figure comes from one snapshot of the database. A reservation is
# in exactly one state, so it is either counted as open or as settled, never both.
_SPEND_SQL = text(
    """
WITH c AS (
    SELECT (cycle_start AT TIME ZONE 'UTC')::date AS first_day,
           (SELECT (min(n.cycle_start) AT TIME ZONE 'UTC')::date FROM budget_cycles n
             WHERE n.confirmed AND n.cycle_start > b.cycle_start) AS end_day
      FROM budget_cycles b WHERE b.cycle_start = :start
), l AS (
    SELECT (r.settled_at AT TIME ZONE 'UTC')::date AS day, sum(r.settled_usd) AS usd
      FROM budget_reservations r, c
     WHERE r.state = 'settled'
       AND (r.settled_at AT TIME ZONE 'UTC')::date >= c.first_day
       AND (c.end_day IS NULL OR (r.settled_at AT TIME ZONE 'UTC')::date < c.end_day)
     GROUP BY 1
), p AS (
    SELECT u.day, sum(u.provider_usd) AS usd
      FROM usage_reconciliations u, c
     WHERE u.day >= c.first_day AND (c.end_day IS NULL OR u.day < c.end_day)
     GROUP BY u.day
), d AS (
    SELECT coalesce(l.usd, 0) AS l_usd, coalesce(p.usd, 0) AS p_usd
      FROM l FULL OUTER JOIN p ON l.day = p.day
)
SELECT coalesce(sum(l_usd), 0), coalesce(sum(p_usd), 0), coalesce(sum(greatest(l_usd, p_usd)), 0),
       (SELECT coalesce(sum(r.reserved_usd), 0) FROM budget_reservations r, c
         WHERE r.state IN ('open', 'orphaned')
           AND (r.cycle_start = :start
                OR (c.end_day IS NULL AND r.cycle_start < :start)
                OR ((r.created_at AT TIME ZONE 'UTC')::date >= c.first_day
                    AND (c.end_day IS NULL
                         OR (r.created_at AT TIME ZONE 'UTC')::date < c.end_day))))
  FROM d
"""
)


async def cycle_spend_in(session: AsyncSession, cycle_start: datetime) -> CycleSpend:
    """`cycle_spend` inside the caller's transaction (the reservation path uses this)."""
    row = (await session.execute(_SPEND_SQL, {"start": cycle_start})).one()
    ledger, provider, per_day_max, open_reserved = (Decimal(v) for v in row)
    with localcontext(EXACT_CONTEXT):
        effective = per_day_max + open_reserved
    return CycleSpend(ledger, provider, open_reserved, effective)


async def cycle_spend(db: Database, cycle_start: datetime) -> CycleSpend:
    async with db.session() as session:
        return await cycle_spend_in(session, cycle_start)


async def spend_by_line(db: Database, cycle_start: datetime) -> dict[str, Decimal]:
    """Settled spend of each of the cycle's lines."""
    async with db.session() as session:
        result = await session.execute(
            text("SELECT line, spent_usd FROM budget_lines WHERE cycle_start = :s ORDER BY line"),
            {"s": cycle_start},
        )
        return {line: Decimal(spent) for line, spent in result}
