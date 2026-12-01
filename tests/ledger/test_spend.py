from datetime import date
from decimal import Decimal

from tars.ledger.spend import CycleSpend, cycle_spend, spend_by_line
from tests.db.helpers import dt
from tests.ledger.helpers import (
    FIRST_START,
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
