"""Reserve money before a paid call, settle it afterwards, and never overspend.

Every money-moving operation is one database transaction, and its checks read rows it has
locked. Lock order is fixed, which makes the operations deadlock-free:

    reserve  : the cycle row, then the line row, then a new reservation row is inserted
    settle   : the reservation row (one conditional UPDATE), then the cycle row, then the line
    release  : the same as settle
    sweep    : reservation rows only, taken with SKIP LOCKED and never waiting

Two reservations of one cycle exclude each other on the cycle row, so each sees the other's
insert before it checks. A state change (settle, release, sweep) is a single conditional
UPDATE on the reservation's state, so of two concurrent callers only one matches the row;
the other changes nothing and gets `ReservationNotOpen`.

The cycle charged is always the one `tars_ensure_cycle` returns: the database function
decides rollover, and nothing here creates budget rows. A reservation is settled against
the cycle and line it was reserved on, whatever the clock says by then.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from typing import Any, Literal
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.core.models import BudgetReservationRow
from tars.core.yamlio import EXACT_CONTEXT, check_money_digits
from tars.gateway.config import round_up_micro
from tars.ledger.budget import BudgetConfig, agent_of
from tars.ledger.cycle import CycleBounds
from tars.ledger.errors import (
    BudgetExhausted,
    CycleChanged,
    HardStopReached,
    InvalidAmount,
    LedgerError,
    NoCurrentCycle,
    ReservationNotOpen,
    RunIdRequired,
)
from tars.ledger.spend import cycle_spend_in

log = get_logger(__name__)

MAX_AMOUNT = Decimal("99999999.999999")  # the largest value of NUMERIC(14,6)
_OPEN_STATES = ("open", "orphaned")
_MAX_ATTEMPTS = 3


class _Restart(Exception):
    """The set of cycles to check changed under the reservation: start it over."""


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Reservation:
    id: UUID
    cycle_start: datetime
    line: str
    amount_usd: Decimal


@dataclass(frozen=True)
class CycleView:
    charging: CycleBounds
    pending: CycleBounds | None


def _money(value: object, *, what: str, allow_zero: bool) -> Decimal:
    """`value` rounded UP to the column's scale, or `InvalidAmount`."""
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise InvalidAmount(f"{what} must be a Decimal")
    try:
        check_money_digits(value)
    except ValueError as exc:
        raise InvalidAmount(f"{what}: {exc}") from None
    if value < 0 or (value == 0 and not allow_zero):
        raise InvalidAmount(f"{what} must be {'zero or ' if allow_zero else ''}positive")
    rounded = round_up_micro(value)  # after the sign check: -0.0000001 must not become 0
    if rounded > MAX_AMOUNT:
        raise InvalidAmount(f"{what} does not fit the database column")
    return rounded


def _is_no_cycle(exc: DBAPIError) -> bool:
    message = str(exc.orig)
    return "no_cycle_seeded" in message or "no_budget_config" in message


async def _call_ensure(
    session: AsyncSession, cycle_sql: str, clock: Callable[[], datetime]
) -> datetime:
    try:
        if cycle_sql == "test_clock":
            result = await session.execute(
                text("SELECT tars_ensure_cycle_at(:now)"), {"now": clock()}
            )
        else:
            result = await session.execute(text("SELECT tars_ensure_cycle()"))
        return result.scalar_one()
    except DBAPIError as exc:
        if _is_no_cycle(exc):
            raise NoCurrentCycle from None
        raise


async def _bounds(session: AsyncSession, start: datetime) -> CycleBounds:
    row = (
        await session.execute(
            text(
                "SELECT cycle_start, cycle_end, confirmed FROM budget_cycles WHERE cycle_start=:s"
            ),
            {"s": start},
        )
    ).one()
    return CycleBounds(row[0], row[1], row[2])


async def ensure_cycle(
    db: Database,
    *,
    cycle_sql: Literal["server_now", "test_clock"] = "server_now",
    clock: Callable[[], datetime] = utcnow,
) -> CycleBounds:
    """The charging cycle, proposing the next one if the current one has ended. Needs
    EXECUTE on `tars_ensure_cycle` (`tars_ensure_cycle_at` for "test_clock": migrator only)."""
    async with db.session() as session:
        start = await _call_ensure(session, cycle_sql, clock)
        bounds = await _bounds(session, start)
        await session.commit()
        return bounds


async def current_cycle(db: Database) -> CycleView:
    """The charging cycle and the pending proposal, by plain SELECTs: nothing is created."""
    async with db.session() as session:
        rows = (
            await session.execute(
                text(
                    "SELECT cycle_start, cycle_end, confirmed FROM budget_cycles"
                    " ORDER BY cycle_start"
                )
            )
        ).all()
    confirmed = [CycleBounds(r[0], r[1], True) for r in rows if r[2]]
    pending = [CycleBounds(r[0], r[1], False) for r in rows if not r[2]]
    if not confirmed:
        raise NoCurrentCycle
    return CycleView(confirmed[-1], pending[-1] if pending else None)


class Ledger:
    """`cycle_sql="test_clock"` asks the database for the charging cycle as of `clock()`
    (`tars_ensure_cycle_at`, callable only by the migrator role). The role that runs the
    ledger's own statements has no such right, so tests pass `cycle_db`, a migrator-role
    database used for that one call; every reservation, settlement, release and sweep still
    runs on `db`."""

    def __init__(
        self,
        db: Database,
        budget: BudgetConfig,
        bus: EventBus,
        clock: Callable[[], datetime] = utcnow,
        cycle_sql: Literal["server_now", "test_clock"] = "server_now",
        *,
        cycle_db: Database | None = None,
    ) -> None:
        self._db = db
        self._budget = budget
        self._bus = bus
        self._clock = clock
        self._cycle_sql = cycle_sql
        self._cycle_db = cycle_db

    @property
    def budget(self) -> BudgetConfig:
        """The budget configuration this ledger charges against (read-only)."""
        return self._budget

    # -- reserve ---------------------------------------------------------------------

    async def reserve(
        self,
        *,
        purpose: str,
        run_id: UUID | None,
        amount_usd: Decimal,
        run_cap_usd: Decimal | None = None,
    ) -> Reservation:
        amount = _money(amount_usd, what="reservation", allow_zero=False)
        line = self._budget.line_for_purpose(purpose)
        agent = agent_of(purpose)
        caps = self._budget.agent_caps.get(agent)
        if run_cap_usd is not None:
            run_cap_usd = _money(run_cap_usd, what="run cap", allow_zero=False)
        if run_id is None and (run_cap_usd is not None or (caps and caps.per_run_usd is not None)):
            raise RunIdRequired(purpose)
        now = self._clock().astimezone(UTC)
        for _ in range(_MAX_ATTEMPTS):
            try:
                return await self._reserve_once(
                    purpose=purpose, run_id=run_id, amount=amount, run_cap_usd=run_cap_usd,
                    line=line, agent=agent, caps=caps, now=now,
                )  # fmt: skip
            except _Restart:
                continue
        raise CycleChanged

    async def _newest_confirmed(self, s: AsyncSession) -> datetime | None:
        """The newest confirmed cycle that has started: the one whose days contain "now"."""
        if self._cycle_sql == "test_clock":
            now_sql, params = ":now", {"now": self._clock()}
        else:
            now_sql, params = "now()", {}
        result = await s.execute(
            text(
                "SELECT max(cycle_start) FROM budget_cycles"
                f" WHERE confirmed AND cycle_start <= {now_sql}"
            ),
            params,
        )
        return result.scalar_one()

    async def _reserve_once(
        self,
        *,
        purpose: str,
        run_id: UUID | None,
        amount: Decimal,
        run_cap_usd: Decimal | None,
        line: str,
        agent: str,
        caps: Any,
        now: datetime,
    ) -> Reservation:
        separate_cycle_call = self._cycle_sql == "test_clock"
        if separate_cycle_call:
            async with (self._cycle_db or self._db).session() as cycle_session:
                cycle_start = await _call_ensure(cycle_session, self._cycle_sql, self._clock)
                await cycle_session.commit()

        async with self._db.session() as s:
            if not separate_cycle_call:
                cycle_start = await _call_ensure(s, self._cycle_sql, self._clock)

            # Which cycles to check is decided while holding their locks. (1) Lock the
            # charging cycle. (2) Read the newest confirmed cycle: it is the one whose days
            # contain "now", the charging cycle in every normal case. If it is a later one,
            # (3) lock it too (ascending start order). (4) Read once more with every lock
            # held; a confirmation needs the predecessor's row lock, so none can commit now,
            # but if the set changed anyway the attempt restarts rather than use a stale set.
            locked: dict[datetime, tuple[Decimal, Decimal]] = {}

            async def lock(start: datetime) -> None:
                row = (
                    await s.execute(
                        text(
                            "SELECT credit_usd, hard_stop_usd FROM budget_cycles"
                            " WHERE cycle_start = :s FOR UPDATE"
                        ),
                        {"s": start},
                    )
                ).one()
                locked[start] = (Decimal(row[0]), Decimal(row[1]))

            await lock(cycle_start)
            current = await self._newest_confirmed(s)
            if current is not None and current != cycle_start:
                if current < cycle_start:
                    raise _Restart  # locking it now would break the ascending order
                await lock(current)
            if await self._newest_confirmed(s) != current:
                raise _Restart
            checked = sorted(locked)
            line_row = (
                await s.execute(
                    text(
                        "SELECT cap_usd, reserved_usd, spent_usd FROM budget_lines"
                        " WHERE cycle_start = :s AND line = :l FOR UPDATE"
                    ),
                    {"s": cycle_start, "l": line},
                )
            ).one_or_none()
            # every read below happens with the cycle and line rows held
            raises: dict[tuple[datetime, str | None], Decimal] = {
                (start, key): Decimal(total)
                for start, key, total in await s.execute(
                    text(
                        "SELECT cycle_start, line, sum(amount_usd) FROM budget_cap_raises"
                        " WHERE cycle_start IN (:a, :b) GROUP BY cycle_start, line"
                    ),
                    {"a": checked[0], "b": checked[-1]},
                )
            }

            refusal: LedgerError | None = None
            with localcontext(EXACT_CONTEXT):
                for start in checked:
                    spend = await cycle_spend_in(s, start)
                    credit, hard_stop = locked[start]
                    ceiling = min(hard_stop + raises.get((start, None), Decimal(0)), credit)
                    if spend.effective_usd + amount > ceiling:
                        refusal = HardStopReached(start, spend.effective_usd, ceiling)
                        break
                if refusal is not None:
                    pass
                elif line_row is None:
                    refusal = BudgetExhausted("line", line, amount, Decimal(0))
                else:
                    cap, reserved, spent = (Decimal(v) for v in line_row)
                    available = cap + raises.get((cycle_start, line), Decimal(0)) - reserved - spent
                    if amount > available:
                        refusal = BudgetExhausted("line", line, amount, max(available, Decimal(0)))
            if refusal is None:
                refusal = await self._check_run_and_day(
                    s, run_id=run_id, run_cap_usd=run_cap_usd, agent=agent, caps=caps,
                    amount=amount, now=now,
                )  # fmt: skip
            if refusal is not None:
                await s.commit()  # nothing was written but the cycle proposal; keep that
                raise refusal

            reservation_id = uuid4()
            s.add(
                BudgetReservationRow(
                    id=reservation_id,
                    line=line,
                    run_id=run_id,
                    reserved_usd=amount,
                    state="open",
                    cycle_start=cycle_start,
                    agent=agent,
                    created_at=now,
                )
            )
            await s.flush()
            await _adjust(s, cycle_start, line, reserved=amount, spent=Decimal(0))
            await s.commit()
        return Reservation(reservation_id, cycle_start, line, amount)

    async def _check_run_and_day(
        self,
        s: AsyncSession,
        *,
        run_id: UUID | None,
        run_cap_usd: Decimal | None,
        agent: str,
        caps: Any,
        amount: Decimal,
        now: datetime,
    ) -> LedgerError | None:
        used = (
            "coalesce(sum(CASE state WHEN 'settled' THEN settled_usd WHEN 'released' THEN 0"
            " ELSE reserved_usd END), 0)"
        )
        if run_id is not None:
            row = (
                await s.execute(
                    text(
                        f"SELECT {used}, coalesce(array_agg(DISTINCT agent), '{{}}')"
                        " FROM budget_reservations WHERE run_id = :r"
                    ),
                    {"r": run_id},
                )
            ).one()
            # the tightest per-run cap among this purpose's agent, every agent already
            # working under this run, and the caller's own cap (which can only lower it)
            run_caps = [run_cap_usd] if run_cap_usd is not None else []
            for name in {agent, *(a for a in row[1] if a is not None)}:
                agent_caps = self._budget.agent_caps.get(name)
                if agent_caps is not None and agent_caps.per_run_usd is not None:
                    run_caps.append(agent_caps.per_run_usd)
            if run_caps:
                with localcontext(EXACT_CONTEXT):
                    available = min(run_caps) - Decimal(row[0])
                    if amount > available:
                        return BudgetExhausted(
                            "run", str(run_id), amount, max(available, Decimal(0))
                        )
        if caps is not None and caps.per_day_usd is not None:
            day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
            row = await s.execute(
                text(
                    f"SELECT {used} FROM budget_reservations"
                    " WHERE agent = :a AND created_at >= :d0 AND created_at < :d1"
                ),
                {"a": agent, "d0": day0, "d1": day0 + timedelta(days=1)},
            )
            with localcontext(EXACT_CONTEXT):
                available = caps.per_day_usd - Decimal(row.scalar_one())
                if amount > available:
                    return BudgetExhausted("day", agent, amount, max(available, Decimal(0)))
        return None

    # -- settle and release ----------------------------------------------------------

    async def settle(self, reservation_id: UUID, actual_usd: Decimal) -> None:
        actual = _money(actual_usd, what="settlement", allow_zero=True)
        now = self._clock().astimezone(UTC)
        async with self._db.session() as s:
            row = (
                await s.execute(
                    text(
                        "UPDATE budget_reservations SET state = 'settled', settled_usd = :a,"
                        " settled_at = :t WHERE id = :i AND state IN ('open', 'orphaned')"
                        " RETURNING cycle_start, line, reserved_usd, run_id"
                    ),
                    {"a": actual, "t": now, "i": reservation_id},
                )
            ).one_or_none()
            if row is None:
                await s.rollback()
                raise ReservationNotOpen(reservation_id)
            cycle_start, line, reserved, run_id = row
            reserved = Decimal(reserved)
            await _adjust(s, cycle_start, line, reserved=-reserved, spent=actual)
            await s.commit()
        if actual > reserved:
            await self._alert(
                "settlement_exceeded_reservation",
                run_id,
                reservation_id=str(reservation_id),
                cycle_start=cycle_start.isoformat(),
                line=line,
                reserved_usd=str(reserved),
                actual_usd=str(actual),
            )

    async def release(self, reservation_id: UUID) -> None:
        """For a call that was not billed. Only an unsettled reservation can be released."""
        now = self._clock().astimezone(UTC)
        async with self._db.session() as s:
            row = (
                await s.execute(
                    text(
                        "UPDATE budget_reservations SET state = 'released', settled_at = :t"
                        " WHERE id = :i AND state IN ('open', 'orphaned')"
                        " RETURNING cycle_start, line, reserved_usd"
                    ),
                    {"t": now, "i": reservation_id},
                )
            ).one_or_none()
            if row is None:
                await s.rollback()
                raise ReservationNotOpen(reservation_id)
            cycle_start, line, reserved = row
            await _adjust(s, cycle_start, line, reserved=-Decimal(reserved), spent=Decimal(0))
            await s.commit()

    # -- orphans ---------------------------------------------------------------------

    async def sweep_orphans(self) -> int:
        """Mark reservations open for longer than the orphan TTL as orphaned.

        They stay counted at the reserved amount (cycle and line figures are untouched) and
        each raises an alert. Rows a settle or release holds are skipped, never waited for.
        """
        cutoff = self._clock().astimezone(UTC) - self._budget.orphan_ttl
        async with self._db.session() as s:
            rows = (
                await s.execute(
                    text(
                        "UPDATE budget_reservations SET state = 'orphaned' WHERE state = 'open'"
                        " AND id IN (SELECT id FROM budget_reservations WHERE state = 'open'"
                        "   AND created_at < :cutoff ORDER BY id FOR UPDATE SKIP LOCKED)"
                        " RETURNING id, cycle_start, line, reserved_usd, run_id"
                    ),
                    {"cutoff": cutoff},
                )
            ).all()
            await s.commit()
        for rid, cycle_start, line, reserved, run_id in rows:
            await self._alert(
                "orphaned_reservation",
                run_id,
                reservation_id=str(rid),
                cycle_start=cycle_start.isoformat(),
                line=line,
                reserved_usd=str(reserved),
            )
        return len(rows)

    async def _alert(self, kind: str, run_id: UUID | None, **payload: str) -> None:
        """Publish after the money change committed. A failure to publish must not make a
        committed change look failed, so it is logged and the change stands."""
        try:
            await self._bus.publish(
                Event(
                    type="alert.raised",
                    source="ledger",
                    run_id=run_id,
                    payload={"kind": kind, **payload},
                )
            )
        except Exception as exc:
            log.warning("ledger.alert_not_published", kind=kind, error=describe_error(exc))


async def _adjust(
    s: AsyncSession, cycle_start: datetime, line: str, *, reserved: Decimal, spent: Decimal
) -> None:
    """Add to the reserved and spent figures: the cycle row first, then the line row."""
    params = {"s": cycle_start, "r": reserved, "p": spent}
    await s.execute(
        text(
            "UPDATE budget_cycles SET reserved_usd = reserved_usd + :r, spent_usd = spent_usd + :p"
            " WHERE cycle_start = :s"
        ),
        params,
    )
    await s.execute(
        text(
            "UPDATE budget_lines SET reserved_usd = reserved_usd + :r, spent_usd = spent_usd + :p"
            " WHERE cycle_start = :s AND line = :l"
        ),
        {**params, "l": line},
    )
