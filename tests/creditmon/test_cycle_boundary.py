"""The reminder that a cycle ended and the next one is not confirmed."""

import asyncio

from tars.creditmon.thresholds import CYCLE_BOUNDARY_TEXT, check_cycle_boundary
from tests.creditmon.conftest import alerts, last_alert, seed_ended_cycle
from tests.ledger.helpers import confirm_pending, count


async def boundary_alerts(db) -> list[dict]:
    return [a for a in await alerts(db) if a["kind"] == "cycle_boundary_unconfirmed"]


async def test_no_boundary_alert_before_the_end(migrator, seeded, bus, db_clock):
    db_clock.set("2031-04-04T23:59:59Z")
    assert not await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    assert await count(migrator, "budget_cycles") == 1


async def test_unconfirmed_cycle_raises_boundary_alert(migrator, seeded, bus, db_clock):  # COST-17
    db_clock.set("2031-04-05T00:00:01Z")
    assert await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    assert await last_alert(migrator) == (
        "cycle_boundary_unconfirmed",
        {
            "charging_start": "2031-03-02T00:00:00+00:00",
            "charging_end": "2031-04-05T00:00:00+00:00",
            "proposed_start": "2031-04-05T00:00:00+00:00",
            "proposed_end": "2031-05-05T00:00:00+00:00",
        },
    )
    db_clock.advance(hours=1)
    assert not await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    db_clock.advance(hours=24)
    assert await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    assert len(await boundary_alerts(migrator)) == 2
    assert await count(migrator, "budget_cycles") == 2  # still one proposal only


async def test_alert_is_not_repeated_within_24_hours_of_the_last(migrator, seeded, bus, db_clock):
    db_clock.set("2031-04-05T00:00:01Z")
    sent = []
    for _ in range(5):
        sent.append(
            await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
        )
        db_clock.advance(hours=5)  # 20 hours in all after the first
    assert sent == [True, False, False, False, False]


async def test_confirmed_cycle_raises_no_boundary_alert(migrator, seeded, bus, db_clock):
    db_clock.set("2031-04-05T00:00:01Z")
    await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    await confirm_pending(migrator)
    db_clock.advance(hours=25)
    assert not await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    assert len(await boundary_alerts(migrator)) == 1


async def test_the_next_unconfirmed_boundary_alerts_again_straight_away(
    migrator, seeded, bus, db_clock
):
    db_clock.set("2031-04-05T00:00:01Z")
    await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    await confirm_pending(migrator)
    db_clock.set("2031-05-05T00:00:01Z")
    assert await check_cycle_boundary(migrator, bus, cycle_sql="test_clock", clock=db_clock)
    assert (await boundary_alerts(migrator))[-1]["proposed_start"] == "2031-05-05T00:00:00+00:00"


async def test_the_alert_is_recorded_in_the_table_when_redis_is_down(
    migrator, seeded, db_clock, db_as, dead_redis
):
    from tars.core.bus import EventBus

    db_clock.set("2031-04-05T00:00:01Z")
    # Redis being down does not lose the event: it is in the table, so no repeat.
    quiet = EventBus(dead_redis, migrator)
    assert await check_cycle_boundary(migrator, quiet, cycle_sql="test_clock", clock=db_clock)
    assert len(await boundary_alerts(migrator)) == 1


def test_the_alert_text_says_old_cycle_keeps_charging():
    assert "keep charging the old cycle" in CYCLE_BOUNDARY_TEXT
    assert "confirm" in CYCLE_BOUNDARY_TEXT


async def test_the_monitors_own_role_proposes_and_alerts_once_on_a_really_ended_cycle(
    db, bus, budget, migrator
):
    await seed_ended_cycle(migrator, budget)
    assert await check_cycle_boundary(db, bus) is True  # the database's own clock
    assert await count(db, "budget_cycles") == 2
    assert await check_cycle_boundary(db, bus) is False
    assert len(await boundary_alerts(db)) == 1
    assert await count(db, "budget_cycles") == 2


async def test_concurrent_checks_on_separate_connections_send_one_alert(
    db_as, redis, budget, migrator
):
    from tars.core.bus import EventBus

    await seed_ended_cycle(migrator, budget)
    callers = []
    for _ in range(4):
        own = db_as("tars_creditmon")
        callers.append((own, EventBus(redis, own)))
    sent = await asyncio.gather(*[check_cycle_boundary(d, b) for d, b in callers])
    assert sorted(sent) == [False, False, False, True]
    assert len(await boundary_alerts(migrator)) == 1
