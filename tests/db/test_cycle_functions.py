from decimal import Decimal
from uuid import uuid4

import pytest

from tests.db.helpers import (
    T0,
    T1,
    RaiseException,
    call_fn,
    dt,
    execute,
    seed_budget_config,
    seed_cycle,
)


async def _cycles(db):
    return await execute(
        db,
        "SELECT cycle_start, cycle_end, confirmed, credit_usd, hard_stop_usd FROM budget_cycles"
        " ORDER BY cycle_start",
    )


async def test_ensure_cycle_refuses_when_nothing_is_seeded(db_as):
    with pytest.raises(RaiseException, match="no_cycle_seeded"):
        await call_fn(db_as("tars_gateway"), "tars_ensure_cycle")


async def test_ensure_cycle_proposes_one_unconfirmed_cycle_after_the_end(db_as):
    migrator = db_as("tars_migrator")
    await seed_budget_config(migrator)
    await seed_cycle(migrator, T0, T1)
    after_end = dt("2031-04-06T10:00Z")
    # inside the cycle: nothing is proposed, the charging cycle is returned
    assert await call_fn(migrator, "tars_ensure_cycle_at", dt("2031-03-20T00:00Z")) == [(T0,)]
    assert len(await _cycles(migrator)) == 1
    # past its end: still charging T0, and exactly one proposal appears however often it is called
    for _ in range(2):
        assert await call_fn(migrator, "tars_ensure_cycle_at", after_end) == [(T0,)]
    rows = await _cycles(migrator)
    assert len(rows) == 2
    assert rows[1][:3] == (T1, dt("2031-05-05T00:00Z"), False)
    assert (rows[1][3], rows[1][4]) == (Decimal(100), Decimal(95))
    assert await execute(migrator, "SELECT count(*) FROM budget_lines") == [(0,)]


async def test_proposed_end_uses_last_day_of_short_months(db_as):
    migrator = db_as("tars_migrator")
    await seed_budget_config(migrator)
    await execute(migrator, "UPDATE budget_config SET cycle_start_day=31")
    await seed_cycle(migrator, dt("2031-01-31T00:00Z"), dt("2031-02-28T00:00Z"))
    await call_fn(migrator, "tars_ensure_cycle_at", dt("2031-03-01T00:00Z"))
    assert (await _cycles(migrator))[1][:2] == (dt("2031-02-28T00:00Z"), dt("2031-03-31T00:00Z"))


async def test_gateway_may_call_ensure_cycle(db_as):
    migrator = db_as("tars_migrator")
    await seed_budget_config(migrator)
    await seed_cycle(migrator, dt("2020-01-01T00:00Z"), dt("2020-02-01T00:00Z"))
    for role in ("tars_gateway", "tars_creditmon"):
        assert await call_fn(db_as(role), "tars_ensure_cycle") == [(dt("2020-01-01T00:00Z"),)]


async def test_confirm_cycle_sets_end_and_creates_lines(db_as):
    migrator, control = db_as("tars_migrator"), db_as("tars_control")
    await seed_budget_config(migrator)
    await seed_cycle(migrator, T0, T1)
    await call_fn(migrator, "tars_ensure_cycle_at", dt("2031-04-06T00:00Z"))
    action = uuid4()
    await execute(
        control,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (:a,'confirm_cycle_end','cycle','cli','cli:test',now(),'done')",
        a=action,
    )
    new_end = dt("2031-05-09T00:00Z")
    await call_fn(control, "tars_confirm_cycle", T1, new_end, action)
    assert (await _cycles(migrator))[1][:3] == (T1, new_end, True)
    lines = await execute(control, "SELECT line, cap_usd FROM budget_lines ORDER BY line")
    assert lines == [("agents", 40), ("evals", 10)]


@pytest.mark.parametrize(
    ("start", "end", "reason"),
    [
        (T1, dt("2031-05-09T12:00Z"), "end not at midnight UTC"),
        (T1, dt("2031-04-04T00:00Z"), "end not after start"),
        (dt("2031-09-09T00:00Z"), dt("2031-10-09T00:00Z"), "no unconfirmed cycle"),  # no proposal
        (T0, dt("2031-05-09T00:00Z"), "no unconfirmed cycle"),  # already confirmed
    ],
)
async def test_confirm_cycle_refuses_bad_requests(start, end, reason, db_as):
    migrator, control = db_as("tars_migrator"), db_as("tars_control")
    await seed_budget_config(migrator)
    await seed_cycle(migrator, T0, T1)
    await call_fn(migrator, "tars_ensure_cycle_at", dt("2031-04-06T00:00Z"))
    action = uuid4()
    await execute(
        control,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (:a,'confirm_cycle_end','cycle','cli','cli:test',now(),'done')",
        a=action,
    )
    with pytest.raises(RaiseException, match=f"cycle_confirm_refused: {reason}"):
        await call_fn(control, "tars_confirm_cycle", start, end, action)


async def test_confirm_cycle_requires_an_existing_control_action(db_as):
    migrator, control = db_as("tars_migrator"), db_as("tars_control")
    await seed_budget_config(migrator)
    await seed_cycle(migrator, T0, T1)
    await call_fn(migrator, "tars_ensure_cycle_at", dt("2031-04-06T00:00Z"))
    new_end = dt("2031-05-09T00:00Z")
    for action in (None, uuid4()):
        with pytest.raises(RaiseException, match="cycle_confirm_refused: unknown control action"):
            await call_fn(control, "tars_confirm_cycle", T1, new_end, action)
    assert (await _cycles(migrator))[1][2] is False
