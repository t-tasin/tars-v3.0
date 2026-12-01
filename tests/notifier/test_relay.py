"""Turning `alert.raised` events into notification rows: one each, across restarts and
concurrent runs, and only for alerts."""

from __future__ import annotations

import asyncio

from tars.core.events import Event
from tars.notifier.delivery import relay_alerts
from tests.notifier.conftest import insert_notification, notification_rows


async def alert(bus, kind, **payload) -> int:
    return await bus.publish(
        Event(type="alert.raised", source="test", payload={"kind": kind, **payload})
    )


async def test_each_alert_event_becomes_one_notification(notifier_db, bus):  # COST-13
    for kind in ["reconciliation_gap", "orphaned_reservation", "provider_key_rejected"]:
        await alert(bus, kind)
    assert await relay_alerts(notifier_db, bus) == 3
    assert await relay_alerts(notifier_db, bus) == 0
    rows = await notification_rows(notifier_db)
    assert sorted(r["kind"] for r in rows) == [
        "alert:orphaned_reservation",
        "alert:provider_key_rejected",
        "alert:reconciliation_gap",
    ]
    assert all(r["delivery_status"] == "pending" and r["attempts"] == 0 for r in rows)
    assert [r["source_event_seq"] for r in rows] == [1, 2, 3]
    assert rows[0]["payload"]["kind"] == "reconciliation_gap"


async def test_alert_relay_after_restart_inserts_no_duplicates(db_as, bus):
    first = db_as("tars_notifier")
    await alert(bus, "reconciliation_gap")
    await alert(bus, "orphaned_reservation")
    assert await relay_alerts(first, bus) == 2
    await alert(bus, "provider_key_rejected")

    restarted = db_as("tars_notifier")  # a new process: nothing remembered but the table
    assert await relay_alerts(restarted, bus) == 1
    assert await relay_alerts(restarted, bus) == 0
    rows = await notification_rows(restarted)
    assert [r["source_event_seq"] for r in rows] == [1, 2, 3]


async def test_an_event_seen_twice_produces_one_row(db_as, bus):
    """Two runs overlapping (a restart racing the old process) read the same events."""
    await alert(bus, "reconciliation_gap")
    await alert(bus, "orphaned_reservation")
    a, b = db_as("tars_notifier"), db_as("tars_notifier")
    counts = await asyncio.gather(relay_alerts(a, bus), relay_alerts(b, bus))
    assert sum(counts) == 2
    assert len(await notification_rows(a)) == 2


async def test_only_alert_events_are_relayed_and_the_position_moves_past_others(notifier_db, bus):
    await bus.publish(Event(type="run.started", source="t", payload={}))
    await alert(bus, "reconciliation_gap")
    await bus.publish(Event(type="credit.threshold_crossed", source="t", payload={}))
    assert await relay_alerts(notifier_db, bus) == 1
    await bus.publish(Event(type="run.finished", source="t", payload={}))
    assert await relay_alerts(notifier_db, bus) == 0
    (row,) = await notification_rows(notifier_db)
    assert row["source_event_seq"] == 2


async def test_alerts_beyond_one_page_are_all_relayed(notifier_db, bus):
    for i in range(5):
        await alert(bus, "reconciliation_gap", n=str(i))
        await bus.publish(Event(type="noise", source="t", payload={}))
    assert await relay_alerts(notifier_db, bus, page_size=2) == 5
    assert len(await notification_rows(notifier_db)) == 5


async def test_credit_rows_do_not_move_the_position(notifier_db, migrator, bus):
    await insert_notification(migrator, kind="credit_threshold", payload="{}")  # no event seq
    await alert(bus, "reconciliation_gap")
    assert await relay_alerts(notifier_db, bus) == 1


async def test_a_missing_or_odd_kind_still_becomes_a_row(notifier_db, bus):
    await bus.publish(Event(type="alert.raised", source="t", payload={}))
    await bus.publish(Event(type="alert.raised", source="t", payload={"kind": 7}))
    await alert(bus, "bad\r\nkind")
    assert await relay_alerts(notifier_db, bus) == 3
    kinds = [r["kind"] for r in await notification_rows(notifier_db)]
    assert all(k.startswith("alert:") and "\n" not in k and "\r" not in k for k in kinds)


async def test_the_notifier_role_is_enough_to_relay(notifier_db, bus):
    # The fixture connects as the notifier role; this documents that it needs nothing more.
    await alert(bus, "reconciliation_gap")
    assert await relay_alerts(notifier_db, bus) == 1
