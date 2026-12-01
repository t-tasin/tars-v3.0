from uuid import UUID

from tars.core.events import Event
from tars.core.events_query import events_after


async def _publish(bus, type_: str, run_id: UUID | None = None) -> int:
    return await bus.publish(Event(type=type_, source="tester", payload={}, run_id=run_id))


async def test_events_after_returns_oldest_first(bus, db):
    await _publish(bus, "system.first")
    await _publish(bus, "system.second")
    await _publish(bus, "system.third")

    events = await events_after(db, after_seq=None)

    assert [e.type for _, e in events] == ["system.first", "system.second", "system.third"]
    assert [s for s, _ in events] == sorted(s for s, _ in events)


async def test_events_after_skips_events_up_to_the_given_sequence(bus, db):
    await _publish(bus, "system.first")
    second = await _publish(bus, "system.second")
    await _publish(bus, "system.third")

    events = await events_after(db, after_seq=second)

    assert [e.type for _, e in events] == ["system.third"]


async def test_events_after_respects_limit(bus, db):
    for i in range(5):
        await _publish(bus, f"system.event_{i}")

    events = await events_after(db, after_seq=None, limit=2)

    assert [e.type for _, e in events] == ["system.event_0", "system.event_1"]


async def test_events_after_filters_by_run_id(bus, db):
    run = UUID(int=1)
    await _publish(bus, "job.dispatched", run_id=run)
    await _publish(bus, "budget.exceeded", run_id=UUID(int=2))
    await _publish(bus, "job.completed", run_id=run)

    events = await events_after(db, after_seq=None, run_id=run)

    assert [e.type for _, e in events] == ["job.dispatched", "job.completed"]


async def test_events_after_returns_pydantic_events_not_orm_rows(bus, db):
    await _publish(bus, "system.demo")

    [(seq, event)] = await events_after(db, after_seq=None)

    assert isinstance(event, Event) and isinstance(seq, int)
