"""Credit warning thresholds: once per cycle, with the facts the owner needs."""

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from tars.creditmon.thresholds import CreditWarningFacts, check_thresholds, credit_warning_facts
from tars.ledger.reservations import ensure_cycle
from tests.creditmon.conftest import add_spend
from tests.db.helpers import dt, execute
from tests.ledger.helpers import FIRST_START, confirm_pending

NOW = datetime(2031, 3, 12, 12, tzinfo=UTC)


async def bump_to(migrator, total: str, at: datetime = NOW) -> None:
    """Make the cycle's settled spend exactly `total`, adding only the difference."""
    have = (
        await execute(migrator, "SELECT coalesce(sum(settled_usd), 0) FROM budget_reservations")
    )[0][0]
    if Decimal(total) > have:
        await add_spend(migrator, Decimal(total) - have, at)


async def notified(db) -> list[tuple[Decimal, datetime]]:
    rows = await execute(
        db,
        "SELECT threshold, cycle_start FROM notifications WHERE kind = 'credit_threshold'"
        " ORDER BY threshold, cycle_start",
    )
    return [(r[0], r[1]) for r in rows]


async def crossed_events(db) -> list[dict]:
    rows = await execute(
        db, "SELECT payload FROM events WHERE type = 'credit.threshold_crossed' ORDER BY seq"
    )
    return [r[0] for r in rows]


async def test_each_threshold_fires_once_per_cycle(db, migrator, seeded, budget, bus):  # COST-09
    for spend in ["49.99", "50.00", "60", "75.01", "75.02", "90.5", "91"]:
        await bump_to(migrator, spend)
        await check_thresholds(db, budget, NOW, bus)
    assert [t for t, _ in await notified(db)] == [Decimal("0.5"), Decimal("0.75"), Decimal("0.9")]
    assert len(await crossed_events(db)) == 3


async def test_just_below_a_threshold_fires_nothing(db, migrator, seeded, budget, bus):
    await bump_to(migrator, "49.99")
    assert await check_thresholds(db, budget, NOW, bus) == []
    assert await notified(db) == [] and await crossed_events(db) == []


async def test_a_jump_past_several_thresholds_fires_each(db, migrator, seeded, budget, bus):
    await bump_to(migrator, "80")
    crossings = await check_thresholds(db, budget, NOW, bus)
    assert [c.threshold for c in crossings] == [Decimal("0.5"), Decimal("0.75")]
    assert all(c.cycle_start == FIRST_START for c in crossings)
    assert await check_thresholds(db, budget, NOW, bus) == []


async def test_the_event_carries_the_facts(db, migrator, seeded, budget, bus):
    await bump_to(migrator, "50")
    await check_thresholds(db, budget, NOW, bus)
    (payload,) = await crossed_events(db)
    assert payload["threshold"] == "0.5"
    assert payload["cycle_start"] == "2031-03-02T00:00:00+00:00"
    assert payload["cycle_end"] == "2031-04-05T00:00:00+00:00"
    assert payload["cycle_confirmed"] is True
    assert payload["spend_usd"] == "50.000000" and payload["credit_usd"] == "100"
    # ten whole days since 2031-03-02: five dollars a day
    assert payload["daily_burn_usd"] == "5.000000"
    assert payload["projected_exhaustion"] == "2031-03-22"
    assert payload["by_line"] == {
        "agents": "50.000000",
        "autopilot": "0.000000",
        "experiments": "0.000000",
    }
    (row,) = await execute(db, "SELECT payload FROM notifications WHERE kind = 'credit_threshold'")
    assert row[0] == payload  # the notification row holds the same facts


async def test_by_line_reads_the_lines_settled_spend(db, migrator, seeded, budget, bus):
    await bump_to(migrator, "50")  # settles on the 'agents' line
    await check_thresholds(db, budget, NOW, bus)
    (payload,) = await crossed_events(db)
    assert payload["by_line"]["agents"] == "50.000000"


async def test_new_cycle_rearms_thresholds(db, migrator, seeded, budget, bus):
    await bump_to(migrator, "60")
    await check_thresholds(db, budget, NOW, bus)
    assert len(await notified(db)) == 1
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=lambda: dt("2031-04-05T00:00:01Z"))
    await confirm_pending(migrator)
    later = datetime(2031, 4, 10, 12, tzinfo=UTC)
    await add_spend(migrator, Decimal("55"), later)
    crossings = await check_thresholds(db, budget, later, bus)
    assert [c.threshold for c in crossings] == [Decimal("0.5")]
    starts = {s for _, s in await notified(db)}
    assert starts == {FIRST_START, dt("2031-04-05T00:00Z")}


async def test_an_unconfirmed_proposal_does_not_rearm_anything(db, migrator, seeded, budget, bus):
    await bump_to(migrator, "60")
    await check_thresholds(db, budget, NOW, bus)
    await ensure_cycle(migrator, cycle_sql="test_clock", clock=lambda: dt("2031-04-05T00:00:01Z"))
    later = datetime(2031, 4, 10, 12, tzinfo=UTC)
    assert await check_thresholds(db, budget, later, bus) == []
    assert len(await notified(db)) == 1


async def test_two_checks_at_once_notify_once(db, migrator, seeded, budget, bus):
    import asyncio

    await bump_to(migrator, "50")
    await asyncio.gather(*[check_thresholds(db, budget, NOW, bus) for _ in range(4)])
    assert len(await notified(db)) == 1 and len(await crossed_events(db)) == 1


def facts(**kw) -> CreditWarningFacts:
    base = dict(
        threshold=Decimal("0.5"),
        spend_usd=Decimal("50"),
        credit_usd=Decimal("100"),
        hard_stop_usd=Decimal("97"),
        cycle_start=dt("2031-03-02T00:00Z"),
        cycle_end=dt("2031-04-05T00:00Z"),
        cycle_confirmed=True,
        now=dt("2031-03-12T12:00Z"),
        by_line={},
    )
    return credit_warning_facts(**{**base, **kw})


def test_facts_burn_and_projection():
    f = facts()  # 10 whole days elapsed
    assert f.daily_burn_usd == Decimal("5") and f.projected_exhaustion == date(2031, 3, 22)


def test_projection_rounds_the_days_up():
    f = facts(spend_usd=Decimal("50"), hard_stop_usd=Decimal("98"))  # 48 / 5 = 9.6 days
    assert f.projected_exhaustion == date(2031, 3, 22)


def test_no_projection_when_exhaustion_falls_after_the_cycle():
    f = facts(spend_usd=Decimal("10"), now=dt("2031-03-12T12:00Z"))  # 1 dollar a day
    assert f.projected_exhaustion is None


def test_projection_on_the_end_day_is_none():
    f = facts(spend_usd=Decimal("30"), now=dt("2031-03-12T12:00Z"), hard_stop_usd=Decimal("97"))
    # burn 3/day, 67/3 = 22.33 -> 23 days -> 2031-04-04: before the end, so kept
    assert f.projected_exhaustion == date(2031, 4, 4)
    g = facts(spend_usd=Decimal("30"), cycle_end=dt("2031-04-04T00:00Z"))
    assert g.projected_exhaustion is None  # on or after the end


def test_no_burn_no_projection_and_a_day_one_floor():
    assert facts(spend_usd=Decimal("0")).projected_exhaustion is None
    f = facts(now=dt("2031-03-02T05:00Z"), spend_usd=Decimal("50"))  # zero whole days: divide by 1
    assert f.daily_burn_usd == Decimal("50") and f.projected_exhaustion == date(2031, 3, 3)


def test_spend_past_the_hard_stop_projects_today():
    f = facts(spend_usd=Decimal("98"))
    assert f.projected_exhaustion == date(2031, 3, 12)


def test_burn_is_money_with_six_decimals():
    f = facts(spend_usd=Decimal("50"), now=dt("2031-03-05T00:00Z"))  # 3 days
    assert f.daily_burn_usd == Decimal("16.666667")


def test_payload_is_strings_and_iso_timestamps():
    p = facts(by_line={"a": Decimal("1.5")}).to_payload()
    assert p["threshold"] == "0.5" and p["cycle_end"] == "2031-04-05T00:00:00+00:00"
    assert p["by_line"] == {"a": "1.5"} and p["projected_exhaustion"] == "2031-03-22"
    assert facts(spend_usd=Decimal("0")).to_payload()["projected_exhaustion"] is None


@pytest.mark.parametrize("bad", [datetime(2031, 3, 12, 12)])
def test_a_naive_now_is_refused(bad):
    with pytest.raises(ValueError):
        facts(now=bad)


async def test_a_threshold_row_without_its_event_is_announced_by_the_next_run(
    db, migrator, seeded, budget, bus, redis
):
    from tars.core.bus import EventBus

    class Failing(EventBus):
        async def publish(self, event):
            raise RuntimeError("event insert failed")

    await bump_to(migrator, "50")
    with pytest.raises(RuntimeError):
        await check_thresholds(db, budget, NOW, Failing(redis, db))
    assert len(await notified(db)) == 1 and await crossed_events(db) == []
    crossings = await check_thresholds(db, budget, NOW, bus)
    assert [c.threshold for c in crossings] == [Decimal("0.5")]
    assert len(await crossed_events(db)) == 1 and len(await notified(db)) == 1
    assert await check_thresholds(db, budget, NOW, bus) == []
    assert len(await crossed_events(db)) == 1
