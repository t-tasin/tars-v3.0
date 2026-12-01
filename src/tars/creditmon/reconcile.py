"""Compare the ledger with the provider's own daily cost figures.

One row per (UTC day, model, workspace). A day is judged only once it is settled: the
provider's data was refreshed after the day ended, and enough time has passed that late
revisions are unlikely (the provider's data lags and can change). Until then the row is kept,
and `cycle_spend` still reads its provider figure, so an early, higher provider figure can
only make the spend limits stricter; but no gap alert is raised.

Figures are dollars rounded up to the database's six decimals, on both sides of every
comparison, so a stored figure compares equal to the one it was stored from.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import select, text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.logging import get_logger
from tars.core.models import UsageReconciliationRow
from tars.creditmon.alerts import raise_alert, raise_alert_once
from tars.creditmon.usage_source import NEVER_REFRESHED, ProviderDailyCost, UsageSource
from tars.gateway.config import round_up_micro

log = get_logger(__name__)

_MICRO = Decimal("0.000001")
_ZERO = Decimal(0)
_ONE = Decimal(1)

_LEDGER_SQL = text(
    """
SELECT (created_at AT TIME ZONE 'UTC')::date AS day, model, sum(usd)
  FROM llm_calls
 WHERE created_at >= :first AND created_at < :after
   AND price_version <> 'local'
 GROUP BY 1, 2
HAVING sum(usd) > 0
"""
)


@dataclass
class _Pending:
    kind: str
    key: tuple[date, str, str]
    payload: dict[str, str]


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def _end_of(day: date) -> datetime:
    return _midnight(day) + timedelta(days=1)


def _ratio(ledger: Decimal, provider: Decimal) -> Decimal:
    provider = max(provider, _ZERO)  # a negative figure is never a denominator
    if provider == 0:
        return _ZERO if ledger == 0 else _ONE
    if ledger == 0:
        return _ONE
    return abs(provider - ledger) / provider


async def reconcile_window(
    db: Database,
    source: UsageSource,
    now: datetime,
    bus: EventBus,
    *,
    tars_workspace_id: str,
    days_back: int = 7,
    settle_after: timedelta = timedelta(hours=48),
    tolerance: Decimal = Decimal("0.02"),
) -> list[UsageReconciliationRow]:
    """Read `[today - days_back, today)` from the provider and bring the stored rows up to
    date; raise an alert for every settled row that disagrees (or, outside the TARS
    workspace, that shows any spend). Returns the window's rows, oldest day first."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(UTC)
    today = now.date()
    first_day = today - timedelta(days=days_back)
    report = await source.daily_costs(first_day, today)
    refreshed = report.data_refreshed_at.astimezone(UTC)

    # A negative line (a credit or adjustment) counts as zero in every figure and is reported
    # on its own; every other line is stored and judged as usual.
    provider: dict[tuple[date, str, str], Decimal] = {}
    negatives: list[ProviderDailyCost] = [
        n for n in report.negative_lines if first_day <= n.day < today
    ]
    for item in report.rows:
        if not first_day <= item.day < today:
            continue
        if item.usd < 0:
            negatives.append(item)
            continue
        key = (item.day, item.model, item.workspace_id)
        provider[key] = provider.get(key, _ZERO) + item.usd
    provider = {k: round_up_micro(v) for k, v in provider.items()}
    for n in negatives:
        provider.setdefault((n.day, n.model, n.workspace_id), _ZERO)

    pending: list[_Pending] = []
    async with db.session() as session:
        ledger = {
            (day, model): Decimal(usd)
            for day, model, usd in await session.execute(
                _LEDGER_SQL, {"first": _midnight(first_day), "after": _midnight(today)}
            )
        }
        existing = {
            (r.day, r.model, r.workspace_id): r
            for r in (
                await session.execute(
                    select(UsageReconciliationRow).where(
                        UsageReconciliationRow.day >= first_day, UsageReconciliationRow.day < today
                    )
                )
            ).scalars()
        }
        keys = set(provider) | set(existing)
        keys |= {(day, model, tars_workspace_id) for day, model in ledger}
        rows: list[UsageReconciliationRow] = []
        for key in sorted(keys):
            day, model, workspace = key
            ours = workspace == tars_workspace_id
            ledger_usd = ledger.get((day, model), _ZERO) if ours else _ZERO
            provider_usd = provider.get(key, _ZERO)
            ratio = _ratio(ledger_usd, provider_usd)
            settled = refreshed >= _end_of(day) and now >= _end_of(day) + settle_after
            row = existing.get(key)
            if row is None:
                row = UsageReconciliationRow(
                    day=day,
                    model=model,
                    workspace_id=workspace,
                    revisions=0,
                    alerted=False,
                    first_read_at=now,
                )
                session.add(row)
            elif row.provider_usd != provider_usd:
                row.revisions += 1
                row.alerted = False  # a revised figure is judged afresh
            row.ledger_usd = ledger_usd
            row.provider_usd = provider_usd
            row.delta = provider_usd - ledger_usd
            row.delta_ratio = ratio.quantize(_MICRO, rounding=ROUND_HALF_UP)
            row.settled = settled
            row.data_refreshed_at = None if refreshed == NEVER_REFRESHED else refreshed
            row.last_read_at = now
            gap = ratio > tolerance if ours else provider_usd > 0
            if settled and gap and not row.alerted:
                pending.append(_Pending("gap" if ours else "outside", key, _payload(ours, row)))
            elif not gap:
                row.alerted = False
            rows.append(row)
        await session.commit()

    for n in negatives:
        try:
            await raise_alert_once(
                db, bus, "provider_negative_amount", _negative_payload(n), now=now
            )
        except Exception as exc:  # no record is kept, so the next run raises it again
            log.warning(
                "reconcile.alert_not_published",
                kind="provider_negative_amount",
                error=describe_error(exc),
            )

    for item in pending:
        kind = "reconciliation_gap" if item.kind == "gap" else "spend_outside_tars_workspace"
        try:
            await raise_alert(bus, kind, item.payload)
        except Exception as exc:  # the row stays un-alerted, so the next run tries again
            log.warning("reconcile.alert_not_published", kind=kind, error=describe_error(exc))
            continue
        async with db.session() as session:
            await session.execute(
                text(
                    "UPDATE usage_reconciliations SET alerted = true"
                    " WHERE day = :d AND model = :m AND workspace_id = :w"
                ),
                {"d": item.key[0], "m": item.key[1], "w": item.key[2]},
            )
            await session.commit()
        for row in rows:
            if (row.day, row.model, row.workspace_id) == item.key:
                row.alerted = True
    return rows


_MAX_ID = 100


def _negative_payload(line: ProviderDailyCost) -> dict[str, str]:
    """Only identifiers (cut to a safe length) and the amount: nothing else from the provider."""
    return {
        "day": line.day.isoformat(),
        "workspace_id": line.workspace_id[:_MAX_ID],
        "model": line.model[:_MAX_ID],
        "amount": format(line.usd, "f"),
    }


def _payload(ours: bool, row: UsageReconciliationRow) -> dict[str, str]:
    common = {"day": row.day.isoformat(), "model": row.model, "workspace_id": row.workspace_id}
    if not ours:
        return {**common, "usd": str(row.provider_usd.quantize(_MICRO))}
    return {
        **common,
        "ledger_usd": str(row.ledger_usd.quantize(_MICRO)),
        "provider_usd": str(row.provider_usd.quantize(_MICRO)),
        "delta_ratio": str(row.delta_ratio),
    }
