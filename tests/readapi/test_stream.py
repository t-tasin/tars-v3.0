import asyncio
from collections.abc import AsyncIterator
from datetime import datetime
from uuid import uuid4

from tars.core.bus import EventBus
from tars.core.events import Event
from tars.readapi.app import create_app
from tars.readapi.stream import bus_listener
from tests.db.helpers import execute
from tests.readapi.sse import SseClient
from tests.waiting import wait_for_subscriber, wait_until


def open_stream(app, auth, *, last_event_id=None, query=""):
    headers = dict(auth)
    if last_event_id is not None:
        headers["Last-Event-ID"] = str(last_event_id)
    return SseClient(app, "/v1/stream", headers, query)


async def publish_n(bus: EventBus, n: int, run_id=None) -> list[int]:
    return [
        await bus.publish(Event(type="demo.tick", source="test", payload={"i": i}, run_id=run_id))
        for i in range(n)
    ]


async def test_stream_shows_run_stage_by_stage(app, auth, redis, recorder):  # OBS-07
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        await wait_for_subscriber(redis)
        run = await recorder.start_run("demo", "exit")
        async with recorder.stage(run, "a"):
            pass
        await recorder.finish_run(run, "succeeded")
        events = await s.take(4)
    assert [e.event for e in events] == [
        "run.started",
        "run.stage_started",
        "run.stage_finished",
        "run.finished",
    ]
    assert {e.data["run_id"] for e in events} == {str(run)}
    assert [e.seq for e in events] == sorted(e.seq for e in events)


async def test_envelope_has_version_1(app, auth, bus):
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        event = Event(type="demo.tick", source="tester", payload={"k": "v"}, run_id=uuid4())
        seq = await bus.publish(event)
        (got,) = await s.take(1)
    assert got.id == str(seq) and got.event == "demo.tick"
    assert set(got.data) == {
        "v", "seq", "id", "type", "source", "run_id", "trace_id", "created_at", "payload",
    }  # fmt: skip
    assert got.data["v"] == 1 and got.data["seq"] == seq
    assert got.data["id"] == str(event.id) and got.data["type"] == "demo.tick"
    assert got.data["source"] == "tester" and got.data["run_id"] == str(event.run_id)
    assert got.data["trace_id"] == event.trace_id and got.data["payload"] == {"k": "v"}
    assert datetime.fromisoformat(got.data["created_at"]).utcoffset() is not None


async def test_response_is_an_event_stream(app, auth):
    async with open_stream(app, auth) as s:
        assert s.status == 200
        assert s.response_headers["content-type"].startswith("text/event-stream")
        assert "no-cache" in s.response_headers["cache-control"]


async def test_stream_without_last_event_id_starts_at_now(app, auth, bus):
    await publish_n(bus, 3)
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        (seq,) = await publish_n(bus, 1)
        (got,) = await s.take(1)
    assert got.seq == seq


async def test_reconnect_with_last_event_id_has_no_gap_or_duplicate(
    app, auth, bus, bus_with_dead_redis, redis
):  # OBS-07
    async with open_stream(app, auth) as first:
        await first.wait_comment("stream open")
        await wait_for_subscriber(redis)
        await publish_n(bus, 3)
        seqs_first = [e.seq for e in await first.take(3)]
    # while no client is connected, the live bus is down: five events reach only the database
    sent = await publish_n(bus_with_dead_redis, 5)
    async with open_stream(app, auth, last_event_id=seqs_first[-1]) as second:
        seqs_second = [e.seq for e in await second.take(5)]
        assert second.nothing_pending()
    assert seqs_second == list(range(seqs_first[-1] + 1, seqs_first[-1] + 6)) == sent


async def test_replay_then_live_has_no_gap_or_duplicate(db, app, auth, bus, redis, readapi_db):
    """Events keep arriving while an old backlog is replayed in small pages."""
    small = create_app(
        readapi_db,
        bus_listener(EventBus(redis, readapi_db), readapi_db),
        app.state.client_tokens,
        catchup_s=0.1,
        page_size=2,
    )
    backlog = await publish_n(bus, 7)
    async with open_stream(small, auth, last_event_id=0) as s:
        await wait_for_subscriber(redis)
        live = await publish_n(bus, 6)
        got = [e.seq for e in await s.take(13)]
        await asyncio.sleep(0.3)  # a stray duplicate would arrive within a few catch-up rounds
        assert s.nothing_pending()
    assert got == backlog + live == list(range(1, 14))


async def test_events_published_while_redis_is_down_still_arrive(
    app, auth, bus_with_dead_redis
):  # OBS-07
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        sent = await publish_n(bus_with_dead_redis, 3)
        got = [e.seq for e in await s.take(3)]
    assert got == sent


async def test_a_failing_live_listener_does_not_stop_the_stream(
    readapi_db, client_tokens, auth, bus
):
    def broken() -> AsyncIterator[tuple[int, Event]]:
        async def gen():
            raise ConnectionError("bus down")
            yield  # pragma: no cover

        return gen()

    app = create_app(readapi_db, broken, client_tokens, catchup_s=0.1)
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        sent = await publish_n(bus, 3)
        got = [e.seq for e in await s.take(3)]
    assert got == sent


async def test_run_filter(app, auth, bus, redis):
    mine, other = uuid4(), uuid4()
    async with open_stream(app, auth, query=f"run_id={mine}") as s:
        await s.wait_comment("stream open")
        await wait_for_subscriber(redis)
        await publish_n(bus, 2, run_id=other)
        (a,) = await publish_n(bus, 1, run_id=mine)
        await publish_n(bus, 2, run_id=None)
        (b,) = await publish_n(bus, 1, run_id=mine)
        got = [e.seq for e in await s.take(2)]
        await asyncio.sleep(0.3)
        assert s.nothing_pending()
    assert got == [a, b]


async def test_run_filter_applies_to_replay(app, auth, bus):
    mine = uuid4()
    await publish_n(bus, 2)
    (a,) = await publish_n(bus, 1, run_id=mine)
    async with open_stream(app, auth, last_event_id=0, query=f"run_id={mine}") as s:
        (got,) = await s.take(1)
    assert got.seq == a


async def test_heartbeat_comment_is_sent_when_idle(readapi_db, listener, client_tokens, auth):
    app = create_app(readapi_db, listener, client_tokens, heartbeat_s=0.1, catchup_s=0.05)
    async with open_stream(app, auth) as s:
        await s.wait_comment("heartbeat")


async def test_default_heartbeat_is_fifteen_seconds(app):
    assert app.state.heartbeat_s == 15.0


async def test_stream_payloads_are_redacted(app, auth, migrator):  # OBS-06
    secret = "sk-ant-" + "FAKE0123456789abcdef"
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        # written straight to the table, as if a writer had forgotten to redact
        await execute(
            migrator,
            "INSERT INTO events(type, source, payload, trace_id) VALUES"
            " ('demo.leak', 'test', CAST(:p AS jsonb), :tr)",
            p='{"note": "' + secret + '"}',
            tr="e" * 32,
        )
        (got,) = await s.take(1)
    assert secret not in str(s.body)
    assert got.data["payload"]["note"] != secret and "REDACTED" in got.data["payload"]["note"]


async def test_invalid_last_event_id_is_400(app, auth):
    for bad in ("abc", "-3", "1.5", ""):
        async with open_stream(app, auth, last_event_id=bad) as s:
            assert s.status == 400, bad


async def test_unauthenticated_stream_is_401(app):
    async with SseClient(app, "/v1/stream") as s:
        assert s.status == 401


async def test_disconnect_ends_the_stream_promptly(app, auth):
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
    # leaving the block waited for the application task to finish; nothing is left running
    assert s._task.done()


async def test_stream_survives_many_concurrent_clients(app, auth, bus, redis):
    async def client(n: int) -> list[int]:
        async with open_stream(app, auth) as s:
            await s.wait_comment("stream open")
            ready.append(n)
            await wait_until(lambda: len(ready) == 3)
            return [e.seq for e in await s.take(4)]

    ready: list[int] = []
    tasks = [asyncio.create_task(client(i)) for i in range(3)]
    await wait_until(lambda: len(ready) == 3)
    sent = await publish_n(bus, 4)
    assert await asyncio.gather(*tasks) == [sent] * 3
