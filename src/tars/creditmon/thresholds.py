"""Credit warning thresholds and the cycle-boundary reminder.

Both work on the charging cycle: the latest confirmed one. Until the owner confirms the
proposed next cycle, spend keeps counting against the old one.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from typing import Any, Literal

from sqlalchemy import text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.events import Event
from tars.creditmon.alerts import SOURCE, event_recorded, exclusive, raise_alert_daily
from tars.ledger.budget import BudgetConfig
from tars.ledger.reservations import current_cycle, ensure_cycle, utcnow
from tars.ledger.spend import cycle_spend, spend_by_line

_MICRO = Decimal("0.000001")

# What the notifier says when it turns a `cycle_boundary_unconfirmed` alert into a message.
CYCLE_BOUNDARY_TEXT = (
    "The billing cycle has ended and the next one is not confirmed. Paid calls keep charging "
    "the old cycle, and its hard stop still applies, until you confirm the new cycle end "
    "through the control service."
)


@dataclass(frozen=True)
class ThresholdCrossing:
    threshold: Decimal
    cycle_start: datetime


@dataclass(frozen=True)
class CreditWarningFacts:
    threshold: Decimal
    cycle_start: datetime
    cycle_end: datetime
    cycle_confirmed: bool
    spend_usd: Decimal
    credit_usd: Decimal
    daily_burn_usd: Decimal
    projected_exhaustion: date | None
    by_line: dict[str, Decimal]

    def to_payload(self) -> dict[str, Any]:
        """Money as strings, timestamps in ISO 8601: the form stored and published."""
        return {
            "threshold": str(self.threshold),
            "cycle_start": self.cycle_start.isoformat(),
            "cycle_end": self.cycle_end.isoformat(),
            "cycle_confirmed": self.cycle_confirmed,
            "spend_usd": str(self.spend_usd),
            "credit_usd": str(self.credit_usd),
            "daily_burn_usd": str(self.daily_burn_usd),
            "projected_exhaustion": (
                None if self.projected_exhaustion is None else self.projected_exhaustion.isoformat()
            ),
            "by_line": {line: str(usd) for line, usd in self.by_line.items()},
        }


def credit_warning_facts(
    *,
    threshold: Decimal,
    spend_usd: Decimal,
    credit_usd: Decimal,
    hard_stop_usd: Decimal,
    cycle_start: datetime,
    cycle_end: datetime,
    cycle_confirmed: bool,
    now: datetime,
    by_line: dict[str, Decimal],
) -> CreditWarningFacts:
    """Burn is spend over the whole days since the cycle began (at least one); exhaustion is
    the day the hard stop would be reached at that burn, or None when that is not before the
    cycle's end or nothing is being spent."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(UTC)
    days = max(1, (now - cycle_start).days)
    burn = (spend_usd / days).quantize(_MICRO, rounding=ROUND_HALF_UP)
    exhaustion: date | None = None
    if burn > 0:
        remaining = hard_stop_usd - spend_usd
        ahead = 0 if remaining <= 0 else int((remaining / burn).to_integral_value(ROUND_CEILING))
        exhaustion = now.date() + timedelta(days=ahead)
        if exhaustion >= cycle_end.astimezone(UTC).date():
            exhaustion = None
    return CreditWarningFacts(
        threshold=threshold,
        cycle_start=cycle_start,
        cycle_end=cycle_end,
        cycle_confirmed=cycle_confirmed,
        spend_usd=spend_usd,
        credit_usd=credit_usd,
        daily_burn_usd=burn,
        projected_exhaustion=exhaustion,
        by_line=by_line,
    )


async def _record_once(db: Database, facts: CreditWarningFacts) -> bool:
    """Insert the notification row; False when this threshold already has one this cycle."""
    async with db.session() as session:
        inserted = (
            await session.execute(
                text(
                    "INSERT INTO notifications(kind, threshold, cycle_start, payload)"
                    " VALUES ('credit_threshold', :t, :c, CAST(:p AS jsonb))"
                    " ON CONFLICT (kind, threshold, cycle_start) WHERE kind = 'credit_threshold'"
                    " DO NOTHING RETURNING id"
                ),
                {"t": facts.threshold, "c": facts.cycle_start, "p": json.dumps(facts.to_payload())},
            )
        ).first()
        await session.commit()
    return inserted is not None


async def check_thresholds(
    db: Database, budget: BudgetConfig, now: datetime, bus: EventBus
) -> list[ThresholdCrossing]:
    """Record and announce every configured threshold the charging cycle's spend has reached
    and that has not been announced yet this cycle. Returns the new crossings.

    The notification row is the once-per-cycle record and the event follows it. If publishing
    fails the exception propagates; the next run finds the row without its event and emits
    it, so nothing is lost. The new crossings (including a repaired one) are returned."""
    charging = (await current_cycle(db)).charging
    spend = await cycle_spend(db, charging.start)
    crossings: list[ThresholdCrossing] = []
    by_line: dict[str, Decimal] | None = None
    for threshold in budget.thresholds:
        if spend.effective_usd < threshold * budget.credit_usd:
            continue
        if by_line is None:
            by_line = await spend_by_line(db, charging.start)
        facts = credit_warning_facts(
            threshold=threshold,
            spend_usd=spend.effective_usd,
            credit_usd=budget.credit_usd,
            hard_stop_usd=budget.hard_stop_usd,
            cycle_start=charging.start,
            cycle_end=charging.end,
            cycle_confirmed=charging.confirmed,
            now=now,
            by_line=by_line,
        )
        await _record_once(db, facts)
        # The row and the event are two writes (the bus owns its own transaction). So every
        # run checks that a recorded threshold has its event, and emits it when it has not:
        # a failure between the two writes loses nothing, it is repaired by the next run.
        key = {"threshold": str(threshold), "cycle_start": charging.start.isoformat()}
        async with exclusive(db, f"threshold:{key['cycle_start']}:{key['threshold']}"):
            if await event_recorded(db, "credit.threshold_crossed", charging.start, key):
                continue
            await bus.publish(
                Event(
                    type="credit.threshold_crossed",
                    source=SOURCE,
                    payload=facts.to_payload(),
                    created_at=now,
                )
            )
        crossings.append(ThresholdCrossing(threshold, charging.start))
    return crossings


async def check_cycle_boundary(
    db: Database,
    bus: EventBus,
    *,
    cycle_sql: Literal["server_now", "test_clock"] = "server_now",
    clock: Callable[[], datetime] = utcnow,
) -> bool:
    """Make sure the next cycle is proposed once the charging one has ended, and remind the
    owner (on first sight, then every 24 hours) while the proposal is unconfirmed. Returns
    whether an alert was raised."""
    await ensure_cycle(db, cycle_sql=cycle_sql, clock=clock)
    view = await current_cycle(db)
    if view.pending is None:
        return False
    proposed_start = view.pending.start.isoformat()
    return await raise_alert_daily(
        db,
        bus,
        "cycle_boundary_unconfirmed",
        {
            "charging_start": view.charging.start.isoformat(),
            "charging_end": view.charging.end.isoformat(),
            "proposed_start": proposed_start,
            "proposed_end": view.pending.end.isoformat(),
        },
        now=clock(),
        subject={"proposed_start": proposed_start},
    )


__all__ = [
    "CYCLE_BOUNDARY_TEXT",
    "CreditWarningFacts",
    "ThresholdCrossing",
    "check_cycle_boundary",
    "check_thresholds",
    "credit_warning_facts",
]
