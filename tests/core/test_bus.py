import asyncio
import json
from uuid import UUID, uuid4

from tars.core.bus import CHANNEL, EventBus
from tars.core.events import Event
from tars.core.events_query import events_after
from tests.waiting import stop, wait_for_subscriber

RUN = UUID(int=42)


async def test_published_event_is_persisted_with_run_and_trace_id(bus, db):  # CORE-04
    seq = await bus.publish(
        Event(type="t.x", source="test", payload={}, run_id=RUN, trace_id="a" * 32)
    )

    [(s, e)] = await events_after(db, after_seq=seq - 1)

    assert s == seq and e.run_id == RUN and e.trace_id == "a" * 32


async def test_publish_returns_increasing_sequence_numbers(bus):
    first = await bus.publish(Event(type="t.a", source="test", payload={}))
    second = await bus.publish(Event(type="t.b", source="test", payload={}))

    assert second > first


async def test_publish_survives_redis_down(bus_with_dead_redis, db):  # CORE-03
    event = Event(type="t.x", source="test", payload={"n": 1})

    seq = await bus_with_dead_redis.publish(event)

    assert (await events_after(db, seq - 1))[0][1].id == event.id


async def test_publish_puts_sequence_and_event_on_the_channel(bus, redis):
    pubsub = redis.pubsub()
    await pubsub.subscribe(CHANNEL)
    event = Event(type="system.demo", source="tester", payload={"n": 1})

    seq = await bus.publish(event)

    message = None
    for _ in range(10):
        message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1)
        if message:
            break
    await pubsub.aclose()
    assert message is not None
    assert message["channel"].decode() == CHANNEL
    envelope = json.loads(message["data"])
    assert envelope["seq"] == seq
    assert Event.model_validate(envelope["event"]) == event


async def test_listen_receives_published_event_with_its_sequence(redis, db):
    publisher = EventBus(redis, db)
    subscriber = EventBus(redis, db)
    received: asyncio.Future[tuple[int, Event]] = asyncio.get_running_loop().create_future()

    async def consume():
        async for item in subscriber.listen():
            received.set_result(item)
            break

    task = asyncio.create_task(consume())
    try:
        await wait_for_subscriber(redis)
        event = Event(type="system.demo", source="tester", payload={"n": 2}, run_id=uuid4())
        seq = await publisher.publish(event)

        assert await asyncio.wait_for(received, timeout=5.0) == (seq, event)
    finally:
        await stop(task)
