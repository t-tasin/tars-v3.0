from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from tars.core.events_query import events_after
from tars.ledger.errors import (
    BudgetExhausted,
    HardStopReached,
    InvalidAmount,
    NoCurrentCycle,
    ReservationNotOpen,
    RunIdRequired,
)
from tars.ledger.reservations import Ledger, Reservation
from tars.ledger.spend import cycle_spend
from tests.db.helpers import InsufficientPrivilege, execute
from tests.ledger.helpers import (
    FIRST_START,
    RUN,
    count,
    cycle_row,
    insert_reconciliation,
    line_row,
    reservation_row,
    set_effective_spend,
)

D = Decimal
SMOKE = "core.smoke"  # the experiments line


async def fill_line(ledger: Ledger, line: str, amount: Decimal) -> Reservation:
    purpose = {"experiments": SMOKE, "autopilot": "autopilot.fix", "agents": "triage.sort"}[line]
    return await ledger.reserve(purpose=purpose, run_id=None, amount_usd=amount)


async def last_event(db_as):
    events = await events_after(db_as("tars_readapi"), 0, limit=1000)
    return events[-1][1] if events else None


async def test_reserve_then_settle_moves_reserved_to_spent(ledger, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1.5"))
    assert (r.cycle_start, r.line, r.amount_usd) == (FIRST_START, "experiments", D("1.5"))
    assert (await line_row(migrator, "experiments"))[1:] == (D("1.5"), D(0))
    assert (await cycle_row(migrator, FIRST_START))[3:5] == (D("1.5"), D(0))
    await ledger.settle(r.id, D("1.2"))
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D("1.2"))
    assert (await cycle_row(migrator, FIRST_START))[3:5] == (D(0), D("1.2"))
    state, reserved, settled, *_ = await reservation_row(migrator, r.id)
    assert (state, reserved, settled) == ("settled", D("1.5"), D("1.2"))


async def test_exhausted_line_raises_typed_error(ledger):  # COST-05
    await fill_line(ledger, "experiments", D("15"))
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))
    assert e.value.scope == "line" and e.value.name == "experiments"
    assert (e.value.needed_usd, e.value.available_usd) == (D("0.01"), D(0))


async def test_hard_stop_at_credit_minus_margin(ledger, migrator, clock):  # COST-10
    await set_effective_spend(migrator, D("96.99"), clock())
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.02"))
    assert (e.value.cycle_start, e.value.hard_stop_usd) == (FIRST_START, D(97))
    await ledger.reserve(
        purpose=SMOKE, run_id=None, amount_usd=D("0.01")
    )  # exactly 97.00 is allowed


async def test_hard_stop_counts_provider_figure_when_higher(ledger, migrator, clock):  # COST-08
    await insert_reconciliation(migrator, clock().date(), "m", "50", "97")
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))
    assert e.value.effective_usd == D(97)


async def test_run_cap_enforced(ledger):  # COST-06
    await ledger.reserve(purpose="autopilot.fix", run_id=RUN, amount_usd=D("1.99"))
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(purpose="autopilot.fix", run_id=RUN, amount_usd=D("0.02"))
    assert e.value.scope == "run"
    await ledger.reserve(purpose="autopilot.fix", run_id=uuid4(), amount_usd=D("0.02"))


async def test_explicit_run_cap_applies_and_the_tighter_cap_wins(ledger):  # COST-06
    run = uuid4()
    await ledger.reserve(purpose="core.smoke", run_id=run, amount_usd=D("0.50"), run_cap_usd=D("1"))
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(
            purpose="core.smoke", run_id=run, amount_usd=D("0.51"), run_cap_usd=D("1")
        )
    assert e.value.scope == "run"
    # autopilot's own 2.00 cap is tighter than a 5.00 token cap
    other = uuid4()
    await ledger.reserve(
        purpose="autopilot.fix", run_id=other, amount_usd=D("1.99"), run_cap_usd=D("5")
    )
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(
            purpose="autopilot.fix", run_id=other, amount_usd=D("0.02"), run_cap_usd=D("5")
        )


async def test_run_cap_counts_settled_at_actual_and_frees_released(ledger):  # COST-06
    run = uuid4()
    a = await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("1"))
    await ledger.settle(a.id, D("0.25"))
    b = await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("1.5"))
    await ledger.release(b.id)
    await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("1.75"))
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("0.01"))


async def test_agent_day_cap_enforced_per_utc_day(ledger, clock):  # COST-06
    clock.set("2031-03-10T23:59:00Z")
    await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.60"))
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.41"))
    assert (e.value.scope, e.value.name) == ("day", "triage")
    clock.set("2031-03-11T00:00:01Z")  # a new UTC day
    await ledger.reserve(purpose="triage.sort", run_id=None, amount_usd=D("0.41"))


async def test_cap_raise_cannot_exceed_credit(ledger, migrator, clock):  # COST-10, COST-11
    action = uuid4()
    await execute(
        migrator,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (:a,'raise_cap','cycle','cli','cli:test',now(),'done')",
        a=action,
    )
    await execute(
        migrator,
        "INSERT INTO budget_cap_raises(cycle_start, line, amount_usd, control_action_id)"
        " VALUES (:s, NULL, 50, :a)",
        s=FIRST_START,
        a=action,
    )
    await set_effective_spend(migrator, D("99.99"), clock())
    with pytest.raises(HardStopReached) as e:
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.02"))
    assert e.value.hard_stop_usd == D(100)  # the raise is bounded by the credit
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))


async def test_line_raise_lifts_only_that_line(ledger, migrator):  # COST-05
    await fill_line(ledger, "experiments", D("15"))
    action = uuid4()
    await execute(
        migrator,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (:a,'raise_cap','line','cli','cli:test',now(),'done')",
        a=action,
    )
    await execute(
        migrator,
        "INSERT INTO budget_cap_raises(cycle_start, line, amount_usd, control_action_id)"
        " VALUES (:s, 'experiments', 2, :a)",
        s=FIRST_START,
        a=action,
    )
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("2"))
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))


async def test_orphaned_reservation_stays_counted(ledger, clock, db_as):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    clock.advance(minutes=16)
    assert await ledger.sweep_orphans() == 1
    assert (await cycle_spend(db_as("tars_readapi"), r.cycle_start)).effective_usd >= D("1")
    event = await last_event(db_as)
    assert event.type == "alert.raised"
    assert event.payload["kind"] == "orphaned_reservation"
    assert event.payload["reservation_id"] == str(r.id)
    assert event.payload["reserved_usd"] == "1.000000"
    # still counted on the line and the cycle, and sweeping again changes nothing
    assert await ledger.sweep_orphans() == 0
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("14.01"))


async def test_sweep_ignores_recent_and_settled_reservations(ledger, clock, migrator):
    fresh = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    old = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await ledger.settle(old.id, D("0.5"))
    clock.advance(minutes=14, seconds=59)
    assert await ledger.sweep_orphans() == 0
    clock.advance(seconds=2)
    assert await ledger.sweep_orphans() == 1
    assert (await reservation_row(migrator, fresh.id))[0] == "orphaned"
    assert (await reservation_row(migrator, old.id))[0] == "settled"


async def test_orphan_can_still_be_settled_with_what_was_really_spent(ledger, clock, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    clock.advance(minutes=20)
    await ledger.sweep_orphans()
    await ledger.settle(r.id, D("0.7"))
    assert (await reservation_row(migrator, r.id))[0] == "settled"
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D("0.7"))


async def test_settling_twice_raises_and_changes_nothing(ledger, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await ledger.settle(r.id, D("0.4"))
    before = (await line_row(migrator, "experiments"), await cycle_row(migrator, FIRST_START))
    with pytest.raises(ReservationNotOpen) as e:
        await ledger.settle(r.id, D("0.9"))
    assert e.value.reservation_id == r.id
    assert before == (
        await line_row(migrator, "experiments"),
        await cycle_row(migrator, FIRST_START),
    )
    assert (await reservation_row(migrator, r.id))[2] == D("0.4")


async def test_releasing_a_settled_reservation_raises_and_frees_nothing(ledger, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await ledger.settle(r.id, D("1"))
    with pytest.raises(ReservationNotOpen):
        await ledger.release(r.id)
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D(1))


async def test_release_frees_the_reserved_amount_once(ledger, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await ledger.release(r.id)
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D(0))
    assert (await cycle_row(migrator, FIRST_START))[3:5] == (D(0), D(0))
    with pytest.raises(ReservationNotOpen):
        await ledger.release(r.id)
    with pytest.raises(ReservationNotOpen):
        await ledger.settle(r.id, D("1"))
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D(0))


async def test_unknown_reservation_is_not_open(ledger):
    with pytest.raises(ReservationNotOpen):
        await ledger.settle(uuid4(), D("1"))
    with pytest.raises(ReservationNotOpen):
        await ledger.release(uuid4())


async def test_overrun_settlement_raises_an_alert_with_ids_and_amounts_only(ledger, db_as):
    r = await ledger.reserve(purpose=SMOKE, run_id=RUN, amount_usd=D("1"))
    await ledger.settle(r.id, D("1.25"))
    event = await last_event(db_as)
    assert event.type == "alert.raised" and event.run_id == RUN
    assert event.payload == {
        "kind": "settlement_exceeded_reservation",
        "reservation_id": str(r.id),
        "cycle_start": FIRST_START.isoformat(),
        "line": "experiments",
        "reserved_usd": "1.000000",
        "actual_usd": "1.250000",
    }


async def test_settling_within_the_reservation_raises_no_alert(ledger, db_as):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await ledger.settle(r.id, D("1"))
    assert await last_event(db_as) is None


@pytest.mark.parametrize("amount", [D(0), D("-0.01"), D("0.0000001") - D("0.0000001")])
async def test_non_positive_reservations_are_refused(ledger, amount):
    with pytest.raises(InvalidAmount):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=amount)


@pytest.mark.parametrize(
    "amount", [D("100000000"), D("1E+30"), D("NaN"), D("Infinity"), 0.5, "1", True]
)
async def test_unrepresentable_or_non_decimal_amounts_are_refused(ledger, amount):
    with pytest.raises(InvalidAmount):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=amount)


async def test_settlement_amounts_are_validated(ledger, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    for bad in (D("-0.000001"), D("100000000"), 1.0, D("NaN")):
        with pytest.raises(InvalidAmount):
            await ledger.settle(r.id, bad)
    assert (await reservation_row(migrator, r.id))[0] == "open"
    await ledger.settle(r.id, D(0))  # a free call is a valid settlement


async def test_reservation_is_rounded_up_and_settlement_never_lower(ledger, migrator):
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.0000011"))
    assert r.amount_usd == D("0.000002")
    assert (await reservation_row(migrator, r.id))[1] == D("0.000002")
    await ledger.settle(r.id, D("0.0000011"))
    assert (await reservation_row(migrator, r.id))[2] == D("0.000002")  # not 0.000001
    assert (await line_row(migrator, "experiments"))[2] == D("0.000002")


async def test_exact_decimal_arithmetic_leaves_no_drift(ledger, migrator):
    for _ in range(10):
        r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.1"))
        await ledger.settle(r.id, D("0.1"))
    assert (await line_row(migrator, "experiments"))[1:] == (D(0), D("1.0"))
    assert (await cycle_row(migrator, FIRST_START))[4] == D("1.0")


async def test_unknown_purpose_is_refused_before_touching_the_database(ledger, migrator):
    from tars.ledger.budget import UnknownPurpose

    with pytest.raises(UnknownPurpose):
        await ledger.reserve(purpose="nobody.knows", run_id=None, amount_usd=D("1"))
    assert await count(migrator, "budget_reservations") == 0


async def test_refused_reservation_leaves_nothing_behind(ledger, migrator):
    await fill_line(ledger, "experiments", D("15"))
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    assert await count(migrator, "budget_reservations") == 1
    assert (await cycle_row(migrator, FIRST_START))[3] == D("15")


async def test_cycle_and_line_figures_always_equal_the_reservation_rows(ledger, migrator, clock):
    made = [await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.7")) for _ in range(4)]
    await ledger.settle(made[0].id, D("0.9"))
    await ledger.settle(made[1].id, D("0.3"))
    await ledger.release(made[2].id)
    clock.advance(minutes=30)
    await ledger.sweep_orphans()  # made[3] is orphaned and stays counted
    cycle = await cycle_row(migrator, FIRST_START)
    line = await line_row(migrator, "experiments")
    assert cycle[3] == line[1] == D("0.7")  # reserved: only the orphan
    assert cycle[4] == line[2] == D("1.2")  # spent: the two settlements
    assert await execute(
        migrator,
        "SELECT coalesce(sum(settled_usd) FILTER (WHERE state='settled'), 0),"
        " coalesce(sum(reserved_usd) FILTER (WHERE state IN ('open','orphaned')), 0)"
        " FROM budget_reservations",
    ) == [(D("1.2"), D("0.7"))]


async def test_no_seeded_cycle_refuses_paid_calls(empty_cycles_ledger):
    with pytest.raises(NoCurrentCycle):
        await empty_cycles_ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("0.01"))


async def test_gateway_role_cannot_change_caps(db_as, ledger):
    gateway = db_as("tars_gateway")
    await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    for statement in (
        "UPDATE budget_lines SET cap_usd = 1000",
        "UPDATE budget_cycles SET hard_stop_usd = 1000",
        "UPDATE budget_cycles SET credit_usd = 1000",
        "INSERT INTO budget_cap_raises(cycle_start, amount_usd, control_action_id)"
        " VALUES (now(), 1, gen_random_uuid())",
        "INSERT INTO budget_config(version, credit_usd, hard_stop_margin_usd, lines, agent_caps,"
        " thresholds, cycle_start_day) VALUES ('x', 1, 0, '{}', '{}', '[]', 1)",
        "UPDATE budget_reservations SET reserved_usd = 0",
    ):
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, statement)


async def test_server_clock_mode_runs_entirely_as_the_gateway_role(
    db_as, migrator, redis, budget, tmp_path
):
    """No injected cycle clock: the gateway role itself calls tars_ensure_cycle().

    Real dates here on purpose: the database's own clock cannot be set by a test."""
    from datetime import UTC, datetime

    from tars.core.bus import EventBus
    from tars.ledger.reservations import ensure_cycle
    from tars.ops.admin import apply_budget_config

    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    env = {
        "TARS_CYCLE_START_AT": (today - timedelta(days=3)).isoformat(),
        "TARS_CYCLE_END_AT": (today + timedelta(days=20)).isoformat(),
        "TARS_CYCLE_START_DAY": "5",
    }
    await apply_budget_config(migrator, budget, env)
    gateway = db_as("tars_gateway")
    live = Ledger(gateway, budget, EventBus(redis, gateway))
    assert (await ensure_cycle(gateway)).start == today - timedelta(days=3)
    r = await live.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    await live.settle(r.id, D("1"))
    assert r.cycle_start == today - timedelta(days=3)
    assert (await cycle_row(migrator, r.cycle_start))[4] == D(1)


async def test_run_capped_agent_must_name_its_run(ledger, migrator):  # COST-06
    for purpose in ("autopilot.fix", "sandbox.passthrough"):
        with pytest.raises(RunIdRequired) as e:
            await ledger.reserve(purpose=purpose, run_id=None, amount_usd=D("0.01"))
        assert e.value.purpose == purpose
    assert await count(migrator, "budget_reservations") == 0
    assert (await cycle_row(migrator, FIRST_START))[3] == D(0)


@pytest.mark.parametrize("purpose", [SMOKE, "triage.sort", "autopilot.fix"])
async def test_an_explicit_run_cap_needs_a_run_id(ledger, migrator, purpose):  # COST-06
    # SMOKE and triage have no per-run cap of their own; autopilot has one
    with pytest.raises(RunIdRequired) as e:
        await ledger.reserve(purpose=purpose, run_id=None, amount_usd=D("0.01"), run_cap_usd=D("1"))
    assert e.value.purpose == purpose
    assert await count(migrator, "budget_reservations") == 0
    assert (await cycle_row(migrator, FIRST_START))[3] == D(0)


async def test_run_cap_counts_every_purpose_of_the_run(ledger):  # COST-06
    run = uuid4()
    await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("1.5"))
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(purpose="sandbox.passthrough", run_id=run, amount_usd=D("0.6"))
    assert (e.value.scope, e.value.available_usd) == ("run", D("0.5"))
    await ledger.reserve(purpose="sandbox.passthrough", run_id=run, amount_usd=D("0.5"))
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("0.01"))


async def test_an_uncapped_purpose_inherits_the_cap_of_the_run(ledger):  # COST-06
    run = uuid4()
    await ledger.reserve(purpose="autopilot.fix", run_id=run, amount_usd=D("1.5"))
    with pytest.raises(BudgetExhausted) as e:
        await ledger.reserve(purpose=SMOKE, run_id=run, amount_usd=D("0.6"))  # core has no cap
    assert e.value.scope == "run"
    await ledger.reserve(purpose=SMOKE, run_id=run, amount_usd=D("0.5"))


async def test_an_explicit_run_cap_lowers_but_never_raises_the_cap(ledger):  # COST-06
    run = uuid4()
    await ledger.reserve(purpose="sandbox.passthrough", run_id=run, amount_usd=D("1.99"))
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(
            purpose="sandbox.passthrough", run_id=run, amount_usd=D("0.02"), run_cap_usd=D("5")
        )
    lowered = uuid4()
    await ledger.reserve(purpose=SMOKE, run_id=lowered, amount_usd=D("0.5"), run_cap_usd=D("0.6"))
    with pytest.raises(BudgetExhausted):
        await ledger.reserve(
            purpose=SMOKE, run_id=lowered, amount_usd=D("0.2"), run_cap_usd=D("0.6")
        )


@pytest.mark.parametrize("cap", [D(0), D("-1"), D("NaN"), D("Infinity"), 2, "2", 2.0, True])
async def test_invalid_run_caps_are_refused(ledger, migrator, cap):
    with pytest.raises(InvalidAmount):
        await ledger.reserve(purpose=SMOKE, run_id=uuid4(), amount_usd=D("1"), run_cap_usd=cap)
    assert await count(migrator, "budget_reservations") == 0


async def test_amounts_just_over_the_column_maximum_raise_the_typed_error(ledger, migrator):
    for amount in (D("99999999.9999991"), D("100000000")):
        with pytest.raises(InvalidAmount):
            await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=amount)
    r = await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("1"))
    for actual in (D("99999999.9999991"), D("100000000")):
        with pytest.raises(InvalidAmount):
            await ledger.settle(r.id, actual)
    assert (await reservation_row(migrator, r.id))[0] == "open"
    # the largest representable amount is refused by the budget, not by the database
    with pytest.raises(HardStopReached):
        await ledger.reserve(purpose=SMOKE, run_id=None, amount_usd=D("99999999.999999"))
