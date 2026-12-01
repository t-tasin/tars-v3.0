"""Sequence order equals commit order: a lower seq is always committed before a higher one."""

import asyncio

import pytest
from sqlalchemy import text

from tars.core.bus import EVENT_APPEND_LOCK, EventBus
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.models import EventRow
from tests.waiting import wait_until

EVENT_WRITERS = ["tars_gateway", "tars_creditmon", "tars_control", "tars_pipeline", "tars_evals"]


def _event(n: int) -> Event:
    return Event(type="t.order", source="test", payload={"n": n})


async def _blocked_on_advisory_lock(pg) -> int:
    import asyncpg

    conn = await asyncpg.connect(pg.admin_dsn)
    try:
        return await conn.fetchval(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
        )
    finally:
        await conn.close()


async def test_a_publisher_waits_for_the_one_before_it_to_commit(bus, db, migrated_db):  # CORE-04
    event_a, event_b = _event(1), _event(2)
    async with db.session() as session_a:
        # Publisher A takes the append lock and inserts, but has not committed.
        await session_a.execute(
            text("SELECT pg_advisory_xact_lock(:key)"), {"key": EVENT_APPEND_LOCK}
        )
        row_a = EventRow(
            id=event_a.id, type=event_a.type, source="test", payload={}, trace_id=event_a.trace_id
        )
        session_a.add(row_a)
        await session_a.flush()
        seq_a = row_a.seq

        publish_b = asyncio.create_task(bus.publish(event_b))

        # B is blocked on the lock: it has no seq yet and a reader sees neither event.
        async def blocked() -> bool:
            return await _blocked_on_advisory_lock(migrated_db) == 1

        await wait_until(blocked)
        assert not publish_b.done()
        assert await events_after(db, after_seq=None) == []

        await session_a.commit()

    seq_b = await asyncio.wait_for(publish_b, timeout=10)
    assert seq_a < seq_b
    assert [e.id for _, e in await events_after(db, after_seq=None)] == [event_a.id, event_b.id]


async def test_concurrent_publishers_and_a_cursor_reader_see_every_event_once_in_order(
    redis, db, db_as
):  # CORE-04
    buses = [EventBus(redis, db_as("tars_pipeline")) for _ in range(6)]
    total = 120
    events = [_event(n) for n in range(total)]
    seen: list[tuple[int, Event]] = []
    done = asyncio.Event()

    async def reader() -> None:
        cursor = 0
        while len(seen) < total:
            batch = await events_after(db, after_seq=cursor)
            seen.extend(batch)
            if batch:
                cursor = batch[-1][0]
            else:
                await asyncio.sleep(0.005)
        done.set()

    reading = asyncio.create_task(reader())
    await asyncio.gather(*(buses[i % len(buses)].publish(e) for i, e in enumerate(events)))
    await asyncio.wait_for(done.wait(), timeout=30)
    await reading

    seqs = [s for s, _ in seen]
    assert seqs == sorted(set(seqs))  # strictly increasing: nothing repeated or reordered
    assert sorted(e.id for _, e in seen) == sorted(e.id for e in events)  # nothing skipped


@pytest.mark.parametrize("role", EVENT_WRITERS)
async def test_every_event_writing_role_can_publish_under_the_lock(role, redis, db_as):
    seq = await EventBus(redis, db_as(role)).publish(_event(0))

    assert seq > 0
