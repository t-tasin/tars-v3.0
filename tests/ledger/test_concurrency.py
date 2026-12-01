"""Many connections at once: the books must balance and no limit may be overspent."""

import asyncio
import random
from decimal import Decimal
from uuid import uuid4

import pytest

from tars.ledger.errors import BudgetExhausted, HardStopReached, ReservationNotOpen
from tars.ledger.reservations import Ledger, Reservation
from tests.db.helpers import execute
from tests.ledger.helpers import (
    FIRST_START,
    cycle_row,
    line_row,
    reservation_row,
    set_effective_spend,
)

D = Decimal
SMOKE = "core.smoke"
WAIT = 60  # a hung transaction or a deadlock fails the test instead of hanging it


@pytest.fixture
def ledgers(ledger_factory):
    """Ten ledgers, each with its own connection pool: separate database connections."""
    return [ledger_factory() for _ in range(10)]


async def run_all(coros):
    return await asyncio.wait_for(asyncio.gather(*coros, return_exceptions=True), WAIT)


def winners(results) -> list[Reservation]:
    return [r for r in results if isinstance(r, Reservation)]


def unexpected(results, allowed: type[Exception] | tuple[type[Exception], ...]):
    return [r for r in results if isinstance(r, BaseException) and not isinstance(r, allowed)]


async def assert_books_balance(migrator) -> None:
    """Reserved and spent on every cycle and every line equal what the reservation rows say."""
    reserved_open = "coalesce(sum(reserved_usd) FILTER (WHERE state IN ('open','orphaned')), 0)"
    settled = "coalesce(sum(settled_usd) FILTER (WHERE state = 'settled'), 0)"
    for start, rsv, spent in await execute(
        migrator,
        f"SELECT cycle_start, {reserved_open}, {settled} FROM budget_reservations"
        " GROUP BY cycle_start",
    ):
        assert (await cycle_row(migrator, start))[3:5] == (rsv, spent)
    for start, line, rsv, spent in await execute(
        migrator,
        f"SELECT cycle_start, line, {reserved_open}, {settled} FROM budget_reservations"
        " GROUP BY cycle_start, line",
    ):
        assert (await line_row(migrator, line, start))[1:] == (rsv, spent), line


async def test_parallel_reservations_never_overspend(ledger, ledgers, migrator):  # COST-04
    # line experiments with $1.00 remaining; 50 concurrent reserve(0.30) on separate connections
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("14"))
    results = await run_all(
        ledgers[i % 10].reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.30")) for i in range(50)
    )
    assert len(winners(results)) == 3
    assert unexpected(results, BudgetExhausted) == []
    assert (await line_row(migrator, "experiments"))[1] == D("14.90")
    assert (await line_row(migrator, "experiments"))[1] <= D("15")
    await assert_books_balance(migrator)


async def test_parallel_reservations_never_cross_the_hard_stop(ledgers, migrator, clock):  # COST-10
    await set_effective_spend(migrator, D("96"), clock())
    results = await run_all(
        ledgers[i % 10].reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.30")) for i in range(40)
    )
    assert len(winners(results)) == 3
    assert unexpected(results, HardStopReached) == []
    assert (await cycle_row(migrator, FIRST_START))[3] == D("0.90")
    await assert_books_balance(migrator)


async def test_parallel_reservations_never_exceed_a_run_cap(ledgers, migrator):  # COST-06
    run = uuid4()
    results = await run_all(
        ledgers[i % 10].reserve(
            purpose="autopilot.fix", run_id=run, amount_usd=D("0.30"), run_cap_usd=D("1")
        )
        for i in range(30)
    )
    assert len(winners(results)) == 3
    assert unexpected(results, BudgetExhausted) == []
    await assert_books_balance(migrator)


async def test_parallel_reservations_never_exceed_a_day_cap(ledgers, migrator):  # COST-06
    results = await run_all(
        ledgers[i % 10].reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.30"))
        for i in range(30)
    )
    assert len(winners(results)) == 3  # per_day_usd is 1.00
    assert unexpected(results, BudgetExhausted) == []
    await assert_books_balance(migrator)


async def test_concurrent_settlements_of_one_reservation_count_once(ledger, ledgers, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    results = await run_all(ledgers[i % 10].settle(r.id, D("0.8")) for i in range(20))
    assert sum(x is None for x in results) == 1
    assert unexpected(results, ReservationNotOpen) == []
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D("0.8"))
    assert (await cycle_row(migrator, FIRST_START))[3:5] == (D(0), D("0.8"))
    await assert_books_balance(migrator)


async def test_settle_and_release_race_never_free_spent_money(ledger, ledgers, migrator):
    made = [
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.5")) for _ in range(10)
    ]
    ops = []
    for i, r in enumerate(made):
        ops.append(ledgers[i % 10].settle(r.id, D("0.5")))
        ops.append(ledgers[(i + 1) % 10].release(r.id))
    results = await run_all(ops)
    assert unexpected(results, ReservationNotOpen) == []
    assert sum(x is None for x in results) == 10  # exactly one of each pair won
    for r in made:
        state = (await reservation_row(migrator, r.id))[0]
        assert state in ("settled", "released")
    await assert_books_balance(migrator)


async def test_sweeping_while_settling_never_loses_a_settlement(ledger, ledgers, migrator, clock):
    made = [
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.5")) for _ in range(12)
    ]
    clock.advance(minutes=20)
    ops = [ledgers[i % 10].settle(r.id, D("0.4")) for i, r in enumerate(made)]
    ops += [ledgers[i].sweep_orphans() for i in range(10)]
    results = await run_all(ops)
    assert [r for r in results if isinstance(r, BaseException)] == []
    states = [(await reservation_row(migrator, r.id))[0] for r in made]
    assert set(states) <= {"settled", "orphaned"}
    await ledger.sweep_orphans()
    for r in made:  # a settle that lost the race to a sweep is still accepted afterwards
        if (await reservation_row(migrator, r.id))[0] == "orphaned":
            await ledger.settle(r.id, D("0.4"))
    assert (await cycle_row(migrator, FIRST_START))[3:5] == (D(0), D("4.8"))
    await assert_books_balance(migrator)


async def test_concurrent_sweeps_alert_each_orphan_once(ledger, ledgers, migrator, clock):
    for _ in range(15):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.1"))
    clock.advance(minutes=20)
    results = await run_all(ledgers[i].sweep_orphans() for i in range(10))
    assert [r for r in results if isinstance(r, BaseException)] == []
    assert sum(results) == 15
    assert await execute(migrator, "SELECT count(*) FROM events WHERE type='alert.raised'") == [
        (15,)
    ]


async def test_mixed_operations_do_not_deadlock_and_the_books_balance(
    ledger, ledgers, migrator, clock
):
    rng = random.Random(7)
    purposes = [SMOKE, "autopilot.fix", "triage.sort"]
    open_ones = [
        await ledger.reserve(purpose=rng.choice(purposes), run_id=uuid4(), amount_usd=D("0.05"))
        for _ in range(30)
    ]
    ops = []
    for i, r in enumerate(open_ones):
        pick = i % 3
        if pick == 0:
            ops.append(ledgers[i % 10].settle(r.id, D("0.07")))
        elif pick == 1:
            ops.append(ledgers[i % 10].release(r.id))
        ops.append(
            ledgers[(i + 3) % 10].reserve(
                purpose=rng.choice(purposes), run_id=uuid4(), amount_usd=D("0.05")
            )
        )
    ops += [ledgers[i].sweep_orphans() for i in range(3)]
    rng.shuffle(ops)
    results = await run_all(ops)
    assert unexpected(results, (BudgetExhausted, HardStopReached, ReservationNotOpen)) == []
    await assert_books_balance(migrator)


async def test_mixed_purposes_of_one_run_never_exceed_the_run_cap(ledgers, migrator):  # COST-06
    run = uuid4()
    purposes = ["autopilot.fix", "sandbox.passthrough", SMOKE]
    results = await run_all(
        ledgers[i % 10].reserve(purpose=purposes[i % 3], run_id=run, amount_usd=D("0.30"))
        for i in range(30)
    )
    assert len(winners(results)) == 6  # the run's cap is 2.00
    assert unexpected(results, BudgetExhausted) == []
    total = await execute(
        migrator, "SELECT sum(reserved_usd) FROM budget_reservations WHERE run_id = :r", r=run
    )
    assert total == [(D("1.80"),)]
    await assert_books_balance(migrator)


async def test_cross_line_reservations_never_cross_the_hard_stop(
    ledgers, migrator, clock
):  # COST-10
    # three purposes on three different lines: only the cycle row serialises them
    await set_effective_spend(migrator, D("96"), clock())
    purposes = [SMOKE, "autopilot.fix", "triage.sort"]
    results = await run_all(
        ledgers[i % 10].reserve(
            purpose=purposes[i % 3], run_id=uuid4() if i % 3 == 1 else None, amount_usd=D("0.30")
        )
        for i in range(30)
    )
    assert len(winners(results)) == 3
    assert unexpected(results, (HardStopReached, BudgetExhausted)) == []
    cycle = await cycle_row(migrator, FIRST_START)
    assert D("96") + cycle[3] <= D("97")
    await assert_books_balance(migrator)


async def test_reservations_and_settlements_racing_across_the_boundary_respect_the_hard_stop(
    ledger, ledgers, migrator, clock, db_as
):  # COST-10
    from tars.ledger.reservations import ensure_cycle
    from tars.ledger.spend import cycle_spend
    from tests.db.helpers import dt
    from tests.ledger.helpers import confirm_pending

    clock.set("2031-04-04T23:59Z")
    old = [await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D(1)) for _ in range(4)]
    clock.set("2031-04-05T00:01Z")
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=clock)
    await confirm_pending(migrator)
    await set_effective_spend(migrator, D(90), clock())  # on the successor's first day
    # the 4.00 still open on the old cycle counts against the successor from the start
    results = await run_all(
        ledgers[i % 10].reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.30")) for i in range(30)
    )
    assert len(winners(results)) == 10  # 90 + 4 open + 3.00 = 97.00
    assert unexpected(results, HardStopReached) == []
    # now the old reservations settle while more reservations race them: nothing more fits
    ops = [ledgers[i].settle(r.id, D(1)) for i, r in enumerate(old)]
    ops += [
        ledgers[i % 10].reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01")) for i in range(20)
    ]
    results = await run_all(ops)
    assert unexpected(results, HardStopReached) == []
    assert winners(results) == []
    figure = await cycle_spend(db_as("tars_readapi"), dt("2031-04-05T00:00Z"))
    assert figure.effective_usd == D(97)
    await assert_books_balance(migrator)


async def test_a_settlement_overrun_waits_for_a_reservation_in_flight_and_is_seen_after_it(
    ledger, ledger_factory, migrator, migrated_db, clock, monkeypatch
):  # COST-10
    from tests.ledger.test_confirm_straddle import waiting_on_a_lock
    from tests.waiting import stop, wait_until

    await set_effective_spend(migrator, D("95"), clock())
    first = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))  # effective 96

    paused, proceed = asyncio.Event(), asyncio.Event()
    original = Ledger._check_run_and_day

    async def gated(self, *args, **kwargs):  # the first reservation holds its locks right here
        if not paused.is_set():
            paused.set()
            await proceed.wait()
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(Ledger, "_check_run_and_day", gated)
    inflight = asyncio.create_task(
        ledger_factory().reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.5"))
    )
    await asyncio.wait_for(paused.wait(), WAIT)
    overrun = asyncio.create_task(ledger_factory().settle(first.id, D("3")))
    try:
        await wait_until(lambda: waiting_on_a_lock(migrated_db, "budget_cycles"))
        assert not overrun.done()  # it waits for the reservation in flight
        proceed.set()
        granted = await asyncio.wait_for(inflight, WAIT)  # it saw the old figures: 96.5 fits
        await asyncio.wait_for(overrun, WAIT)
    finally:
        await stop(inflight)
        await stop(overrun)
    assert granted.amount_usd == D("0.5")
    # the overrun is real money: every reservation from now on sees it (95 + 3 + 0.5 > 97)
    with pytest.raises(HardStopReached):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))
    assert (await cycle_row(migrator, FIRST_START))[3:5] == (
        D("0.5"),
        D("98"),
    )  # the overrun is in the books
    await assert_books_balance(migrator)
