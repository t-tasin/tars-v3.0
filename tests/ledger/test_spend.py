from datetime import date
from decimal import Decimal

import pytest

from tars.ledger.spend import CycleSpend, cycle_spend, spend_by_line
from tests.db.helpers import dt
from tests.ledger.helpers import (
    FIRST_START,
    confirm_pending,
    cycle_row,
    insert_reconciliation,
    set_effective_spend,
)

D = Decimal
SMOKE = "core.smoke"


async def spend(db_as, start=FIRST_START) -> CycleSpend:
    return await cycle_spend(db_as("tars_readapi"), start)


async def test_empty_cycle_has_no_spend(seeded, db_as):
    assert await spend(db_as) == CycleSpend(D(0), D(0), D(0), D(0))


async def test_effective_is_the_per_day_maximum_of_ledger_and_provider(
    seeded, migrator, db_as
):  # COST-08
    # day 1: the provider's figure is higher; day 2: the ledger's is higher; day 3: only provider
    await set_effective_spend(migrator, D("10"), dt("2031-03-10T09:00Z"))
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "9", "30")
    await set_effective_spend(migrator, D("20"), dt("2031-03-11T09:00Z"))
    await insert_reconciliation(migrator, date(2031, 3, 11), "m1", "20", "5")
    await insert_reconciliation(migrator, date(2031, 3, 12), "m1", "0", "4")
    result = await spend(db_as)
    assert result.ledger_usd == D(30)  # plain sums over the cycle's days
    assert result.provider_reconciled_usd == D(39)
    assert result.effective_usd == D(30) + D(20) + D(4)  # max per day: 30, 20, 4
    assert result.effective_usd > max(result.ledger_usd, result.provider_reconciled_usd)


async def test_provider_figure_sums_all_models_and_workspaces(seeded, migrator, db_as):
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "1", "2", workspace="w1")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m2", "1", "3", workspace="w1")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "0", "4", workspace="w2")
    assert (await spend(db_as)).effective_usd == D(9)


async def test_days_outside_the_cycle_are_not_counted(seeded, migrator, db_as, ledger, db_clock):
    await insert_reconciliation(migrator, date(2031, 3, 1), "m", "0", "50")  # day before the start
    assert (await spend(db_as)).provider_reconciled_usd == D(0)
    # a day after a CONFIRMED successor's start belongs to the successor
    await migrator_confirm_next(migrator, db_clock, ledger)
    await insert_reconciliation(migrator, date(2031, 4, 20), "m", "0", "60")
    assert (await spend(db_as)).provider_reconciled_usd == D(0)
    assert (await spend(db_as, dt("2031-04-05T00:00Z"))).provider_reconciled_usd == D(60)


async def migrator_confirm_next(migrator, db_clock, ledger):
    from uuid import uuid4

    from tests.db.helpers import call_fn, execute

    db_clock.set("2031-04-05T00:00:01Z")
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))  # proposes the next
    action = uuid4()
    await execute(
        migrator,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (:a,'confirm_cycle_end','cycle','cli','cli:test',now(),'done')",
        a=action,
    )
    await call_fn(
        migrator, "tars_confirm_cycle", dt("2031-04-05T00:00Z"), dt("2031-05-05T00:00Z"), action
    )


async def test_unconfirmed_overrun_keeps_counting_days_after_the_end(
    seeded, migrator, db_as, ledger, db_clock
):  # COST-11
    db_clock.set("2031-04-07T00:00:01Z")
    await ledger.reserve(
        purpose=SMOKE, run_id=None, amount_usd=D("0.01")
    )  # proposal exists, unconfirmed
    await insert_reconciliation(migrator, date(2031, 4, 6), "m", "0", "40")  # past the old end
    assert (await spend(db_as)).provider_reconciled_usd == D(40)


async def test_open_and_orphaned_reservations_count_at_the_reserved_amount(ledger, clock, db_as):
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    stale = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("2"))
    released = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("4"))
    await ledger.release(released.id)
    clock.advance(minutes=20)
    await ledger.sweep_orphans()
    fresh = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("8"))
    assert fresh and stale
    result = await spend(db_as)
    assert (result.open_reserved_usd, result.effective_usd) == (D(11), D(11))


async def test_ledger_figure_attributes_each_settlement_to_its_utc_day(
    ledger, clock, db_as, migrator
):
    first = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    clock.set("2031-03-10T23:59:59Z")
    await ledger.settle(first.id, D("1"))
    second = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    clock.set("2031-03-11T00:00:00Z")
    await ledger.settle(second.id, D("1"))
    await insert_reconciliation(migrator, date(2031, 3, 10), "m", "1", "1.5")
    assert (await spend(db_as)).effective_usd == D("1.5") + D(1)


async def test_cycle_spent_column_equals_the_settled_reservation_sum(
    ledger, clock, db_as, migrator
):
    for amount, actual in (("1", "0.4"), ("2", "2.5"), ("0.3", "0.3")):
        r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D(amount))
        await ledger.settle(r.id, D(actual))
        clock.advance(hours=7)
    open_one = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.5"))
    assert open_one
    result = await spend(db_as)
    cycle = await cycle_row(migrator, FIRST_START)
    assert result.ledger_usd == cycle[4] == D("3.2")
    assert result.open_reserved_usd == cycle[3] == D("0.5")


async def test_spend_by_line_reports_settled_spend_of_every_line(ledger, db_as):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await ledger.settle(r.id, D("0.75"))
    await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.5"))
    assert await spend_by_line(db_as("tars_readapi"), FIRST_START) == {
        "experiments": D("0.75"),
        "autopilot": D(0),
        "agents": D(0),
    }


SECOND_START = dt("2031-04-05T00:00Z")


async def test_successor_sees_spend_settled_on_its_own_days_during_an_overrun(
    ledger, db_clock, migrator, db_as
):  # COST-10, COST-11
    from tars.ledger.errors import HardStopReached

    db_clock.set("2031-04-06T12:00Z")  # past the unconfirmed end: still charging the old cycle
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("15"))
    assert r.cycle_start == FIRST_START
    await ledger.settle(r.id, D("15"))
    assert (await spend(db_as)).effective_usd == D(15)  # overrun days still count for the old one
    await confirm_pending(migrator)
    assert (await spend(db_as, SECOND_START)).effective_usd == D(15)
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("82.01"))
    assert (e.value.cycle_start, e.value.effective_usd) == (SECOND_START, D(15))
    await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.5"))  # 15.5 <= 97


async def test_old_cycle_figure_drops_the_overrun_days_once_the_successor_is_confirmed(
    ledger, db_clock, migrator, db_as
):
    db_clock.set("2031-04-06T12:00Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("2"))
    await ledger.settle(r.id, D("2"))
    await confirm_pending(migrator)
    old = await spend(db_as)
    assert (old.ledger_usd, old.effective_usd) == (D(0), D(0))
    # the per-cycle and per-line rows stay with the cycle that reserved
    assert (await cycle_row(migrator, FIRST_START))[4] == D(2)


async def test_an_open_reservation_from_the_overrun_is_counted_by_the_successor(
    ledger, db_clock, migrator, db_as
):
    db_clock.set("2031-04-06T12:00Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("3"))
    await confirm_pending(migrator)
    assert (await spend(db_as, SECOND_START)).open_reserved_usd == D(3)
    await ledger.settle(r.id, D("2.5"))  # settled on a day of the successor
    after = await spend(db_as, SECOND_START)
    assert (after.open_reserved_usd, after.ledger_usd, after.effective_usd) == (
        D(0),
        D("2.5"),
        D("2.5"),
    )


async def test_a_reservation_is_never_counted_twice_across_days(ledger, clock, db_as):
    clock.set("2031-03-10T23:00Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    assert (await spend(db_as)).effective_usd == D(1)  # open
    clock.set("2031-03-11T01:00Z")
    await ledger.settle(r.id, D("0.8"))
    after = await spend(db_as)
    assert (after.open_reserved_usd, after.ledger_usd, after.effective_usd) == (
        D(0),
        D("0.8"),
        D("0.8"),
    )


async def test_money_reserved_before_the_confirmation_and_settled_after_moves_with_its_day(
    ledger, db_clock, migrator, db_as
):
    db_clock.set("2031-04-04T23:00Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("4"))
    db_clock.set("2031-04-06T01:00Z")
    await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.1"))  # proposes
    await confirm_pending(migrator)
    await ledger.settle(r.id, D("4"))  # settled on 04-06: a day of the successor
    old = await spend(db_as)
    assert (old.ledger_usd, old.effective_usd) == (D(0), D("0.1"))  # only what it still owns
    assert (await spend(db_as, SECOND_START)).effective_usd == D("4.1")
