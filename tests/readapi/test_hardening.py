"""Stream and error-body behaviour that a hostile or unlucky client can reach."""

import asyncio
import json
import re

import httpx
import pytest

from tars.core.bus import EventBus
from tars.readapi import stream as stream_module
from tars.readapi.app import create_app
from tars.readapi.stream import bus_listener
from tests.db.helpers import execute
from tests.readapi.test_stream import open_stream, publish_n
from tests.waiting import wait_for_subscriber, wait_until

SECRET = "sk-ant-" + "FAKE0123456789abcdef"


async def insert_raw_event(db, event_type: str) -> None:
    """An event written straight to the table, as if a writer had not cleaned its type."""
    await execute(
        db,
        "INSERT INTO events(type, source, payload, trace_id) VALUES (:t, 'test', '{}', :tr)",
        t=event_type,
        tr="e" * 32,
    )


# ---- a Last-Event-ID that is ahead of the log


async def test_last_event_id_far_beyond_the_log_is_refused(app, auth, bus):
    await publish_n(bus, 3)
    async with open_stream(app, auth, last_event_id="999999999999999999") as s:
        assert s.status == 409
        assert json.loads(s.body) == {"error": "last_event_id_ahead_of_log"}


async def test_last_event_id_just_past_the_tail_is_refused_and_the_tail_is_accepted(app, auth, bus):
    await publish_n(bus, 3)
    async with open_stream(app, auth, last_event_id=4) as s:
        assert s.status == 409
    async with open_stream(app, auth, last_event_id=3) as s:
        assert s.status == 200


async def test_last_event_id_zero_is_fine_on_an_empty_log(app, auth):
    async with open_stream(app, auth, last_event_id=0) as s:
        assert s.status == 200


@pytest.mark.parametrize("huge", ["9" * 30, str(2**63), str(2**64), "1" + "0" * 400])
async def test_last_event_id_beyond_64_bits_is_a_client_error(app, auth, huge):
    async with open_stream(app, auth, last_event_id=huge) as s:
        assert s.status == 400
        assert json.loads(s.body) == {"error": "invalid_last_event_id"}


# ---- the event: line


async def test_event_line_is_redacted_and_restricted(app, auth, migrator):
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        await insert_raw_event(migrator, SECRET)
        await insert_raw_event(migrator, "run.started\nid: 99\ndata: {}")
        await insert_raw_event(migrator, "a:b\r\nretry: 1")
        got = await s.take(3)
    assert SECRET not in s.body.decode()
    for line in s.body.decode().split("\n"):
        assert line == "" or line.startswith(("id: ", "event: ", "data: ", ":")), line
    assert all(re.fullmatch(r"[A-Za-z0-9._-]{1,128}", e.event) for e in got)
    assert [e.id for e in got] == [str(e.seq) for e in got]


# ---- error bodies never echo input


@pytest.mark.parametrize(
    "path, params",
    [
        (f"/v1/runs/{SECRET}", {}),
        (f"/v1/runs/{SECRET}/stages", {}),
        ("/v1/runs", {"limit": SECRET}),
        ("/v1/runs", {"limit": 99999, "agent": SECRET}),
        ("/v1/costs/calls", {"since": SECRET}),
        ("/v1/costs/calls", {"run_id": SECRET}),
        ("/v1/approvals", {"status": SECRET}),
        ("/v1/metrics/cost_by_purpose_day", {"day": SECRET}),
        ("/v1/stream", {"run_id": SECRET}),
    ],
)
async def test_validation_errors_do_not_echo_the_input(client, path, params):
    response = await client.get(path, params=params)
    assert response.status_code == 422
    assert SECRET not in response.text and "FAKE0123" not in response.text
    body = response.json()
    assert body["error"] == "invalid_request"
    assert all(set(p) == {"in", "name", "code"} for p in body["parameters"])


async def test_validation_error_names_the_parameter(client):
    body = (await client.get("/v1/runs", params={"limit": "x"})).json()
    assert body["parameters"][0]["in"] == "query" and body["parameters"][0]["name"] == "limit"
    body = (await client.get("/v1/runs/not-a-uuid")).json()
    assert body["parameters"][0]["in"] == "path" and body["parameters"][0]["name"] == "run_id"


async def test_header_input_is_not_echoed(app, auth):
    async with open_stream(app, auth, last_event_id=SECRET) as s:
        assert s.status == 400
        assert SECRET not in s.body.decode()


async def test_404_and_405_bodies_do_not_echo_the_path(client):
    missing = await client.get(f"/v1/{SECRET}")
    assert missing.status_code == 404 and SECRET not in missing.text
    wrong = await client.post(f"/v1/runs?x={SECRET}")
    assert wrong.status_code == 405 and SECRET not in wrong.text
    assert wrong.json()["error"]


async def test_unhandled_error_gives_a_fixed_500_body(app, auth, monkeypatch):
    async def boom(*_a, **_k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr("tars.readapi.app.read_metric", boom)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t", headers=auth) as c:
        response = await c.get("/v1/metrics/local_speed")
    assert response.status_code == 500
    assert response.json() == {"error": "internal_error"}
    assert SECRET not in response.text


# ---- one shared listener


@pytest.fixture
def counted_reads(monkeypatch):
    calls: list[int] = []
    real = stream_module.events_after

    async def counting(*args, **kwargs):
        calls.append(1)
        return await real(*args, **kwargs)

    monkeypatch.setattr(stream_module, "events_after", counting)
    return calls


async def test_n_streams_and_one_event_cost_n_reads_and_one_subscription(
    readapi_db, client_tokens, auth, bus, redis, counted_reads
):
    n = 4
    app = create_app(
        readapi_db,
        bus_listener(EventBus(redis, readapi_db)),
        client_tokens,
        catchup_s=1000,
        heartbeat_s=1000,
    )
    clients = [open_stream(app, auth) for _ in range(n)]
    for c in clients:
        await c.__aenter__()
    try:
        for c in clients:
            await c.wait_comment("stream open")
        await wait_for_subscriber(redis)
        assert (await redis.pubsub_numsub("tars:events"))[0][1] == 1
        counted_reads.clear()
        (seq,) = await publish_n(bus, 1)
        got = [(await c.take(1))[0].seq for c in clients]
        assert got == [seq] * n
        await asyncio.sleep(0.2)
        assert len(counted_reads) == n
    finally:
        for c in clients:
            await c.__aexit__(None, None, None)


async def test_listener_is_stopped_when_the_last_stream_leaves(app, auth, redis):
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        await wait_for_subscriber(redis)
    await wait_until(lambda: app.state.hub.subscribers == 0)

    async def unsubscribed() -> bool:
        return (await redis.pubsub_numsub("tars:events"))[0][1] == 0

    await wait_until(unsubscribed)


async def test_stream_cap_gives_503_with_retry_after(readapi_db, client_tokens, auth, listener):
    app = create_app(readapi_db, listener, client_tokens, max_streams=2, catchup_s=0.1)
    async with open_stream(app, auth) as a, open_stream(app, auth) as b:
        await a.wait_comment("stream open")
        await b.wait_comment("stream open")
        async with open_stream(app, auth) as c:
            assert c.status == 503
            assert int(c.response_headers["retry-after"]) > 0
            assert json.loads(c.body) == {"error": "too_many_streams"}
        # an ordinary request is not counted against the cap
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t", headers=auth) as h:
            assert (await h.get("/v1/runs")).status_code == 200
    # both left: the slots are free again
    await wait_until(lambda: app.state.hub.slots_in_use == 0)
    async with open_stream(app, auth) as d:
        assert d.status == 200


async def test_refused_stream_does_not_hold_a_slot(readapi_db, client_tokens, auth, listener):
    app = create_app(readapi_db, listener, client_tokens, max_streams=1, catchup_s=0.1)
    for _ in range(3):
        async with open_stream(app, auth, last_event_id="999") as s:
            assert s.status == 409
    assert app.state.hub.slots_in_use == 0


class FlakyBus:
    """The real wake-ups, except while `down`, when the connection fails."""

    def __init__(self, real) -> None:
        self.real = real
        self.down = True
        self.starts = 0

    def __call__(self):
        self.starts += 1

        async def gen():
            if self.down:
                raise ConnectionError("bus down")
            async for item in self.real():
                yield item

        return gen()


async def test_stream_recovers_when_the_bus_returns_and_logs_once(
    readapi_db, client_tokens, auth, bus, redis, log_entries
):
    flaky = FlakyBus(bus_listener(EventBus(redis, readapi_db)))
    app = create_app(
        readapi_db, flaky, client_tokens, catchup_s=1000, heartbeat_s=1000, listener_retry_s=0.05
    )
    clients = [open_stream(app, auth) for _ in range(3)]
    for c in clients:
        await c.__aenter__()
    try:
        for c in clients:
            await c.wait_comment("stream open")
        await wait_until(lambda: flaky.starts >= 4)  # it kept trying while down
        (first,) = await publish_n(bus, 1)
        # with the bus down the streams still read on every retry, so nothing is lost
        for c in clients:
            assert [e.seq for e in await c.take(1)] == [first]
        flaky.down = False
        await wait_for_subscriber(redis)
        (second,) = await publish_n(bus, 1)
        for c in clients:
            assert [e.seq for e in await c.take(1)] == [second]
    finally:
        for c in clients:
            await c.__aexit__(None, None, None)
    names = [e["event"] for e in log_entries]
    assert names.count("readapi.stream_listener_down") == 1
    assert names.count("readapi.stream_listener_recovered") == 1


async def test_a_stream_that_never_reads_does_not_block_the_others(app, auth, bus, redis):
    blocked = asyncio.Event()
    started = asyncio.Event()

    async def receive():
        await blocked.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            started.set()
            await blocked.wait()  # a client that stopped reading: send never returns

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": "/v1/stream", "raw_path": b"/v1/stream", "query_string": b"",
        "headers": [(b"authorization", auth["Authorization"].encode())],
        "server": ("t", 80), "client": ("127.0.0.1", 1),
    }  # fmt: skip
    dead = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(started.wait(), 10)
        async with open_stream(app, auth) as live:
            await live.wait_comment("stream open")
            await wait_for_subscriber(redis)
            sent = await publish_n(bus, 20)
            assert [e.seq for e in await live.take(20)] == sent
    finally:
        dead.cancel()
        await asyncio.gather(dead, return_exceptions=True)
        blocked.set()


async def test_wakeups_are_coalesced_not_queued(readapi_db):
    """A subscriber that does not run is one flag, however many wake-ups arrive."""

    async def burst():
        for _ in range(10_000):
            yield None

    hub = stream_module.StreamHub(lambda: burst(), max_streams=10, retry_s=1000)
    idle = hub.subscribe()
    other = hub.subscribe()
    await wait_until(other.is_set)
    assert idle.is_set()
    await hub.unsubscribe(idle)
    await hub.unsubscribe(other)
    assert hub.subscribers == 0
