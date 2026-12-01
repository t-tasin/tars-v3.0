from datetime import timedelta
from decimal import Decimal

import pytest

from tars.ledger.cycle import propose_next_cycle
from tars.ledger.errors import HardStopReached
from tars.ledger.reservations import current_cycle
from tests.db.helpers import (
    InsufficientPrivilege,
    call_fn,
    dt,
    execute,
    seed_budget_config,
    seed_cycle,
)
from tests.ledger.helpers import FIRST, FIRST_START, count, cycle_row, set_effective_spend

D = Decimal
SMOKE = "core.smoke"


async def test_settlement_after_rollover_stays_in_reserving_cycle(
    ledger, db_clock, migrator
):  # COST-17
    db_clock.set("2031-04-04T23:59:59Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    db_clock.set("2031-04-05T00:00:01Z")
    await ledger.settle(r.id, D("0.5"))
    assert r.cycle_start == dt("2031-03-02T00:00Z")
    assert (await cycle_row(migrator, r.cycle_start))[4] == D("0.5")


async def test_rollover_without_confirmation_keeps_charging_old_cycle(
    ledger, migrator, db_clock
):  # COST-11, COST-17
    db_clock.set("2031-04-05T00:00:01Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))
    assert r.cycle_start == dt("2031-03-02T00:00Z")
    p = await cycle_row(migrator, dt("2031-04-05T00:00Z"))
    assert (p[1], p[2]) == (dt("2031-05-05T00:00Z"), False)
    assert await count(migrator, "budget_lines", cycle_start=p[0]) == 0


async def test_old_cycle_hard_stop_still_binds_after_unconfirmed_rollover(
    ledger, db_clock, migrator
):  # COST-10, COST-11
    db_clock.set("2031-04-04T12:00Z")
    await set_effective_spend(migrator, D("96.99"), db_clock())
    db_clock.set("2031-04-06T00:00Z")
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.02"))
    assert e.value.cycle_start == dt("2031-03-02T00:00Z")
    # the refused call still left the pending proposal in place
    assert await count(migrator, "budget_cycles") == 2


async def test_no_second_proposal_while_one_is_pending(ledger, db_clock, migrator):
    db_clock.set("2031-04-05T00:00:01Z")
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))
    db_clock.set("2031-05-06T00:00Z")
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))
    assert await count(migrator, "budget_cycles") == 2 and r.cycle_start == dt("2031-03-02T00:00Z")


async def test_current_cycle_is_read_only(db_as, db_clock, ledger, migrator):
    db_clock.set("2031-04-05T00:00:01Z")
    view = await current_cycle(db_as("tars_readapi"))
    assert view.charging.start == dt("2031-03-02T00:00Z") and view.pending is None
    assert await count(migrator, "budget_cycles") == 1
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))  # proposes
    view = await current_cycle(db_as("tars_readapi"))
    assert view.charging.start == FIRST_START
    assert (view.pending.start, view.pending.confirmed) == (dt("2031-04-05T00:00Z"), False)


def midnight_utc_today():
    # the real date: tars_ensure_cycle() reads the database's own clock, which a test cannot set
    from datetime import UTC, datetime

    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


async def test_gateway_cannot_start_new_cycle_early(db_as):  # SEC-04
    migrator = db_as("tars_migrator")
    await seed_budget_config(migrator)
    today = midnight_utc_today()
    await seed_cycle(migrator, today - timedelta(days=1), today + timedelta(days=2))
    gateway = db_as("tars_gateway")
    await call_fn(gateway, "tars_ensure_cycle")
    assert await count(migrator, "budget_cycles") == 1
    with pytest.raises(InsufficientPrivilege):
        await call_fn(gateway, "tars_ensure_cycle_at", today + timedelta(days=40))
    with pytest.raises(InsufficientPrivilege):
        await execute(gateway, "UPDATE budget_cycles SET cycle_end=now()")


@pytest.mark.parametrize(
    ("prev_end", "day"),
    [("2031-04-05T00:00Z", 5), ("2031-01-31T00:00Z", 31), ("2031-02-28T00:00Z", 31)],
)
async def test_sql_and_python_proposals_agree(prev_end, day, db_as):
    migrator = db_as("tars_migrator")
    await seed_budget_config(migrator)
    await execute(migrator, "UPDATE budget_config SET cycle_start_day=:d", d=day)
    await seed_cycle(migrator, dt("2030-12-01T00:00Z"), dt(prev_end))
    await call_fn(migrator, "tars_ensure_cycle_at", dt(prev_end))
    rows = await execute(migrator, "SELECT cycle_end FROM budget_cycles WHERE NOT confirmed")
    assert rows == [(propose_next_cycle(dt(prev_end), day).end,)]


async def test_apply_budget_config_seeds_first_cycle_once_and_ignores_cycle_env_afterwards(
    admin_cli, migrator
):
    assert (await admin_cli("apply-budget-config", env=FIRST)).exit_code == 0
    out = await admin_cli(
        "apply-budget-config", env={**FIRST, "TARS_CYCLE_END_AT": "2031-04-09T00:00:00+00:00"}
    )
    assert out.exit_code == 0 and "cycle env ignored" in out.stdout
    assert "use tars confirm-cycle-end" in out.stdout
    assert await execute(
        migrator, "SELECT cycle_start, cycle_end, confirmed FROM budget_cycles"
    ) == [(dt("2031-03-02T00:00Z"), dt("2031-04-05T00:00Z"), True)]
    assert await count(migrator, "budget_config") == 2
    assert await execute(migrator, "SELECT line, cap_usd FROM budget_lines ORDER BY line") == [
        ("agents", D(45)),
        ("autopilot", D(40)),
        ("experiments", D(15)),
    ]
    assert await execute(migrator, "SELECT credit_usd, hard_stop_usd FROM budget_cycles") == [
        (D(100), D(97))
    ]
    assert await execute(migrator, "SELECT DISTINCT cycle_start_day FROM budget_config") == [(5,)]


async def test_apply_budget_config_prints_version_and_charging_cycle(admin_cli):
    out = await admin_cli("apply-budget-config", env=FIRST)
    assert "2031-03" in out.stdout and "2031-03-02" in out.stdout and "2031-04-05" in out.stdout


async def test_apply_budget_config_refuses_bad_cycle_env_when_nothing_is_seeded(
    admin_cli, migrator
):
    bad = {**FIRST, "TARS_CYCLE_END_AT": "2031-04-05T10:00:00+00:00"}
    assert (await admin_cli("apply-budget-config", env=bad)).exit_code != 0
    assert (
        await count(migrator, "budget_cycles") == 0 and await count(migrator, "budget_config") == 0
    )
