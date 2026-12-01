"""A confirmation of the successor cycle cannot slip between a reservation's checks."""

import asyncio
from decimal import Decimal
from uuid import uuid4

import asyncpg
import pytest
from sqlalchemy import text

from tars.ledger.errors import CycleChanged, HardStopReached
from tars.ledger.reservations import Ledger, ensure_cycle
from tars.ledger.spend import cycle_spend
from tests.db.helpers import dt, execute
from tests.ledger.helpers import FIRST_START, confirm_pending, count, set_effective_spend
from tests.waiting import stop, wait_until

D = Decimal
SMOKE = "core.smoke"
SECOND_START = dt("2031-04-05T00:00Z")


async def waiting_on_a_lock(pg, fragment: str) -> bool:
    conn = await asyncpg.connect(pg.admin_dsn)
    try:
        return (
            await conn.fetchval(
                "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock'"
                " AND query ILIKE $1",
                f"%{fragment}%",
            )
            > 0
        )
    finally:
        await conn.close()


async def test_confirmation_waits_for_a_reservation_holding_the_predecessor(
    ledger, db_clock, db_as, migrator, migrated_db
):  # COST-10, COST-11
    db_clock.set("2031-04-06T00:30Z")
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=db_clock)  # the proposal
    await set_effective_spend(migrator, D(96), db_clock())

    holder = db_as("tars_gateway")
    async with holder.session() as a:  # a reservation in flight: it holds the charging cycle row
        await a.execute(
            text("SELECT 1 FROM budget_cycles WHERE cycle_start = :s FOR UPDATE"),
            {"s": FIRST_START},
        )
        confirm = asyncio.create_task(confirm_pending(migrator))
        await wait_until(lambda: waiting_on_a_lock(migrated_db, "tars_confirm_cycle"))
        reserve = asyncio.create_task(
            ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1.5"))
        )
        await wait_until(lambda: waiting_on_a_lock(migrated_db, "FROM budget_cycles"))
        assert await count(migrator, "budget_cycles", confirmed=True) == 1  # not confirmed yet
        await a.rollback()
    try:
        await asyncio.wait_for(confirm, 30)
        with pytest.raises(HardStopReached):  # 96.00 + 1.50 passes 97.00, whichever cycle checks
            await asyncio.wait_for(reserve, 30)
    finally:
        await stop(confirm)
        await stop(reserve)
    assert await count(migrator, "budget_reservations", state="open") == 0
    successor = await cycle_spend(db_as("tars_readapi"), SECOND_START)
    assert successor.effective_usd == D(96)


async def test_reservation_that_started_first_finishes_before_the_confirmation_commits(
    ledger, db_clock, migrator, migrated_db, db_as
):
    db_clock.set("2031-04-06T00:30Z")
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=db_clock)
    holder = db_as("tars_gateway")
    async with holder.session() as a:
        await a.execute(
            text("SELECT 1 FROM budget_cycles WHERE cycle_start = :s FOR UPDATE"),
            {"s": FIRST_START},
        )
        reserve = asyncio.create_task(ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1")))
        await wait_until(lambda: waiting_on_a_lock(migrated_db, "FROM budget_cycles"))
        confirm = asyncio.create_task(confirm_pending(migrator))
        await wait_until(lambda: waiting_on_a_lock(migrated_db, "tars_confirm_cycle"))
        await a.rollback()
    try:
        granted = await asyncio.wait_for(reserve, 30)
        await asyncio.wait_for(confirm, 30)
    finally:
        await stop(confirm)
        await stop(reserve)
    assert granted.cycle_start == FIRST_START  # it ran first, against the cycle then in force
    successor = await cycle_spend(db_as("tars_readapi"), SECOND_START)
    assert successor.open_reserved_usd == D(1)  # and the successor counts it from then on


async def test_a_newer_confirmed_cycle_after_the_locks_restarts_the_reservation(
    ledger, db_clock, migrator, monkeypatch
):
    db_clock.set("2031-04-06T00:30Z")
    seen = iter([FIRST_START, SECOND_START, FIRST_START, FIRST_START])

    async def newest(self, session):
        return next(seen)

    monkeypatch.setattr(Ledger, "_newest_confirmed", newest)
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))  # second attempt holds
    assert r.cycle_start == FIRST_START
    assert await count(migrator, "budget_reservations") == 1


async def test_a_cycle_set_that_keeps_changing_is_refused_with_a_typed_error(
    ledger, db_clock, migrator, monkeypatch
):
    db_clock.set("2031-04-06T00:30Z")
    calls = []

    async def newest(self, session):
        calls.append(1)
        return FIRST_START if len(calls) % 2 else SECOND_START

    monkeypatch.setattr(Ledger, "_newest_confirmed", newest)
    with pytest.raises(CycleChanged):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    assert len(calls) == 6  # three attempts of two reads each
    assert await count(migrator, "budget_reservations") == 0


async def test_reservations_racing_a_confirmation_keep_the_successor_within_its_hard_stop(
    ledger_factory, db_clock, migrator, db_as
):
    ledgers = [ledger_factory() for _ in range(10)]
    db_clock.set("2031-04-05T00:01Z")
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=db_clock)
    await set_effective_spend(migrator, D(90), db_clock())
    ops = [
        ledgers[i % 10].reserve(purpose=SMOKE, run_id=uuid4(), amount_usd=D("0.30"))
        for i in range(30)
    ]
    ops.append(confirm_pending(migrator))
    results = await asyncio.wait_for(asyncio.gather(*ops, return_exceptions=True), 60)
    errors = [r for r in results if isinstance(r, BaseException)]
    assert all(isinstance(e, HardStopReached) for e in errors), errors
    assert len(errors) == 30 - 23  # 90 + 6.90 fits under 97.00; a 24th would not
    successor = await cycle_spend(db_as("tars_readapi"), SECOND_START)
    assert successor.effective_usd == D("96.9")
    assert await count(migrator, "budget_cycles", confirmed=True) == 2
    assert await execute(
        migrator, "SELECT count(*) FROM budget_reservations WHERE state = 'open'"
    ) == [(23,)]
