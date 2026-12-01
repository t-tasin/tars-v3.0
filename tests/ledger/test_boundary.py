"""Reservations open across a cycle boundary are counted by the cycle they will settle into."""

from decimal import Decimal
from uuid import uuid4

import pytest

from tars.ledger import reservations
from tars.ledger.errors import BudgetExhausted, HardStopReached
from tars.ledger.reservations import ensure_cycle
from tars.ledger.spend import cycle_spend
from tests.db.helpers import dt
from tests.ledger.helpers import FIRST_START, confirm_pending, set_effective_spend

D = Decimal
SMOKE = "core.smoke"
SECOND_START = dt("2031-04-05T00:00Z")


async def spend(db_as, start=SECOND_START):
    return await cycle_spend(db_as("tars_readapi"), start)


async def confirm_successor(migrator, db_clock) -> None:
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=db_clock)  # proposes it
    await confirm_pending(migrator)


@pytest.mark.parametrize("orphaned", [False, True])
async def test_reservation_open_across_the_boundary_counts_in_the_successor(
    orphaned, ledger, db_clock, migrator, db_as
):  # COST-10, COST-17
    db_clock.set("2031-04-04T23:40Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D(5))
    assert r.cycle_start == FIRST_START
    if orphaned:
        db_clock.set("2031-04-04T23:59:30Z")
        assert await ledger.sweep_orphans() == 1
    db_clock.set("2031-04-05T00:01Z")
    await confirm_successor(migrator, db_clock)
    await set_effective_spend(migrator, D(95), db_clock())  # settled on the successor's days

    figure = await spend(db_as)
    assert (figure.ledger_usd, figure.open_reserved_usd, figure.effective_usd) == (
        D(95),
        D(5),
        D(100),
    )
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(
            purpose="autopilot.fix", run_id=uuid4(), amount_usd=D("1.99")
        )  # 100.00 + 1.99 would pass 97.00
    assert (e.value.cycle_start, e.value.effective_usd) == (SECOND_START, D(100))

    await ledger.settle(r.id, D(5))  # settles on a day of the successor
    after = await spend(db_as)
    assert (after.open_reserved_usd, after.ledger_usd, after.effective_usd) == (
        D(0),
        D(100),
        D(100),
    )
    with pytest.raises(HardStopReached):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))


async def test_a_reservation_matching_several_rules_is_counted_once(
    ledger, db_clock, migrator, db_as
):
    db_clock.set("2031-04-04T23:59Z")
    earlier = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D(5))  # (c) only
    db_clock.set("2031-04-06T00:30Z")
    overrun = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D(3))  # (b) and (c)
    assert earlier.cycle_start == overrun.cycle_start == FIRST_START
    await confirm_successor(migrator, db_clock)
    own = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D(2))  # (a) and (b)
    assert own.cycle_start == SECOND_START
    figure = await spend(db_as)
    assert (figure.open_reserved_usd, figure.effective_usd) == (D(10), D(10))
    # the old cycle, which now has a successor, counts only what it owns or was made on its days
    old = await spend(db_as, FIRST_START)
    assert old.open_reserved_usd == D(8)


async def test_both_hard_stops_must_hold_when_the_charging_cycle_is_not_the_current_one(
    ledger, db_clock, migrator, monkeypatch
):
    db_clock.set("2031-04-06T00:30Z")
    await confirm_successor(migrator, db_clock)
    await set_effective_spend(migrator, D(96), db_clock())  # on the successor's days

    async def stale(session, cycle_sql, clock):  # the owner confirmed a moment after this call
        return FIRST_START

    monkeypatch.setattr(reservations, "_call_ensure", stale)
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1.5"))
    assert e.value.cycle_start == SECOND_START  # the old cycle's own figure would have allowed it
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.5"))
    assert r.cycle_start == FIRST_START  # still charged to the cycle named by the database


async def test_run_cap_value_used_is_the_validated_one(ledger):
    run = uuid4()
    await ledger.reserve(purpose=SMOKE, run_id=run, amount_usd=D("0.5"), run_cap_usd=D("0.6000001"))
    # the cap is the value after validation (rounded up to the column scale): 0.600001
    await ledger.reserve(
        purpose=SMOKE, run_id=run, amount_usd=D("0.100001"), run_cap_usd=D("0.6000001")
    )
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(
            purpose=SMOKE, run_id=run, amount_usd=D("0.000001"), run_cap_usd=D("0.6000001")
        )
    assert e.value.scope == "run"
