import asyncio
from uuid import UUID

from tars.core.bus import CHANNEL, EventBus
from tars.core.events import Event
from tars.core.events_query import events_after
from tests.waiting import stop, wait_for_subscriber, wait_until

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


async def test_publish_puts_only_the_sequence_on_the_channel(bus, redis):
    pubsub = redis.pubsub()
    await pubsub.subscribe(CHANNEL)
    event = Event(type="system.demo", source="tester", payload={"secret": "sk-test-MARKER"})

    seq = await bus.publish(event)

    message = None
    for _ in range(10):
        message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1)
        if message:
            break
    await pubsub.aclose()
    assert message is not None
    assert message["channel"].decode() == CHANNEL
    assert message["data"] == str(seq).encode()


async def test_wakeups_yield_once_per_message_and_ignore_its_content(redis, db):
    subscriber = EventBus(redis, db)
    woken = 0

    async def consume():
        nonlocal woken
        async for _ in subscriber.wakeups():
            woken += 1

    task = asyncio.create_task(consume())
    try:
        await wait_for_subscriber(redis)
        await redis.publish(CHANNEL, b"\xff not even text")
        await EventBus(redis, db).publish(Event(type="system.demo", source="tester", payload={}))
        await wait_until(lambda: woken == 2)
    finally:
        await stop(task)


async def test_a_secret_and_an_address_in_a_payload_are_not_stored(bus, db):
    key = "sk" + "-ant-" + "api03-" + "FAKE" * 3
    event = Event(
        type="t.x",
        source="test",
        payload={"note": f"use {key} and write to jane.doe@example.com", "password": "hunter2"},
    )

    seq = await bus.publish(event)

    [(_, stored)] = await events_after(db, after_seq=seq - 1)
    dump = str(stored.payload)
    assert key not in dump and "jane.doe@example.com" not in dump and "hunter2" not in dump
    assert stored.id == event.id and stored.type == "t.x" and stored.source == "test"


async def test_identifiers_amounts_and_timestamps_in_a_payload_are_unchanged(bus, db):
    payload = {
        "job_id": "20d4cdac-ae4d-4831-8006-62250a3b7bd5",
        "hex": "0123456789abcdef" * 2,
        "total_usd": "1234.567890",
        "at": "2026-12-01T10:11:12.123456+00:00",
        "tokens_used": 12345678,
    }

    seq = await bus.publish(Event(type="t.x", source="test", payload=dict(payload)))

    [(_, stored)] = await events_after(db, after_seq=seq - 1)
    assert stored.payload == payload
