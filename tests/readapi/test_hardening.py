"""Stream and error-body behaviour that a hostile or unlucky client can reach."""

import asyncio
import json
import re

import httpx
import pytest

from tars.core.bus import EventBus
from tars.core.events import Event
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


# ---- no redirects


async def test_trailing_slash_is_a_plain_404_and_never_a_redirect(app, auth):
    transport = httpx.ASGITransport(app=app)
    path = f"/v1/runs/{SECRET}/"
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as anon:
        with_token = await anon.get(path, headers=auth)
        assert with_token.status_code == 404
        assert with_token.json() == {"error": "not_found"}
        without = await anon.get(path)
        assert without.status_code == 401
        for response in (with_token, without):
            assert "location" not in response.headers
            assert SECRET not in response.text and SECRET not in str(response.headers)
        assert (await anon.get("/v1/runs/", headers=auth)).status_code == 404


# ---- the shared listener restarts when its task dies


class Died(BaseException):
    """Not an Exception: the kind of failure `except Exception` does not see."""


async def test_hub_restarts_a_listener_task_that_died(
    readapi_db, client_tokens, auth, bus, redis, log_entries
):
    app = create_app(
        readapi_db,
        bus_listener(EventBus(redis, readapi_db)),
        client_tokens,
        catchup_s=1000,
        heartbeat_s=1000,
        listener_retry_s=0.05,
    )
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        await wait_for_subscriber(redis)
        hub = app.state.hub
        dead = hub._pump
        dead.cancel()  # killed from outside, not by the hub leaving
        await asyncio.gather(dead, return_exceptions=True)
        await wait_until(lambda: hub._pump is not None and hub._pump is not dead)
        await wait_for_subscriber(redis)
        (seq,) = await publish_n(bus, 1)
        assert [e.seq for e in await s.take(1, within=3)] == [seq]  # not the 1000 s timer
    assert [e["event"] for e in log_entries].count("readapi.stream_listener_task_died") == 1


async def test_hub_restarts_after_a_base_exception_in_the_listener(
    readapi_db, client_tokens, auth, bus, redis, log_entries
):
    real = bus_listener(EventBus(redis, readapi_db))
    state = {"first": True}

    def listener():
        async def gen():
            if state["first"]:
                state["first"] = False
                raise Died
            async for item in real():
                yield item

        return gen()

    app = create_app(
        readapi_db, listener, client_tokens, catchup_s=1000, heartbeat_s=1000, listener_retry_s=0.05
    )
    async with open_stream(app, auth) as s:
        await s.wait_comment("stream open")
        await wait_for_subscriber(redis)
        (seq,) = await publish_n(bus, 1)
        assert [e.seq for e in await s.take(1, within=3)] == [seq]
    assert [e["event"] for e in log_entries].count("readapi.stream_listener_task_died") == 1


# ---- slot lifetime


async def _scope(auth, path="/v1/stream"):
    return {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
        "headers": [(b"authorization", auth["Authorization"].encode())],
        "server": ("t", 80), "client": ("127.0.0.1", 1),
    }  # fmt: skip


async def test_slot_is_freed_when_cancelled_before_the_body_starts(app, auth, monkeypatch):
    from starlette.responses import StreamingResponse

    gate = asyncio.Event()
    real_call = StreamingResponse.__call__

    async def held(self, scope, receive, send):
        gate.set()
        await asyncio.Event().wait()  # never gets to start the body
        await real_call(self, scope, receive, send)

    monkeypatch.setattr(StreamingResponse, "__call__", held)

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        pass

    task = asyncio.create_task(app(await _scope(auth), receive, send))
    await asyncio.wait_for(gate.wait(), 10)
    assert app.state.hub.slots_in_use == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert app.state.hub.slots_in_use == 0 and app.state.hub.subscribers == 0


async def test_slot_and_subscription_are_freed_when_cancelled_while_sending(app, auth):
    started = asyncio.Event()
    never = asyncio.Event()

    async def receive():
        await never.wait()

    async def send(message):
        if message["type"] == "http.response.body":
            started.set()
            await never.wait()

    tasks = [asyncio.create_task(app(await _scope(auth), receive, send)) for _ in range(3)]
    await wait_until(lambda: app.state.hub.slots_in_use == 3)
    await asyncio.wait_for(started.wait(), 10)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    # no garbage collection is run here: the release must not depend on it
    assert app.state.hub.slots_in_use == 0 and app.state.hub.subscribers == 0


# ---- lifetime and per-client cap


class Ticker:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_stream_ends_cleanly_after_its_lifetime_and_resumes_without_a_gap(
    readapi_db, client_tokens, auth, bus, listener
):
    ticker = Ticker()
    app = create_app(
        readapi_db,
        listener,
        client_tokens,
        catchup_s=0.05,
        max_stream_s=3600,
        stream_clock=ticker,
    )
    async with open_stream(app, auth) as first:
        await first.wait_comment("stream open")
        sent = await publish_n(bus, 3)
        got = [e.seq for e in await first.take(3)]
        assert got == sent
        assert not first._task.done()
        ticker.now += 3601
        await asyncio.wait_for(first._task, 5)  # the server ended it
    missed = await publish_n(bus, 2)
    async with open_stream(app, auth, last_event_id=got[-1]) as second:
        assert [e.seq for e in await second.take(2)] == missed
        assert second.nothing_pending()


async def _idle_listener():
    """A bus that never says anything: the streams under test only replay."""
    await asyncio.Event().wait()
    yield None  # pragma: no cover


def _ids(chunks: list[str]) -> list[int]:
    return [
        int(line[4:]) for chunk in chunks for line in chunk.split("\n") if line.startswith("id: ")
    ]


async def test_stream_past_its_lifetime_ends_even_while_the_backlog_keeps_filling_pages(
    readapi_db, monkeypatch
):
    ticker = Ticker()
    page_size, reads, limit = 3, [], 40
    seq = 0

    async def endless_backlog(db, after, size, run_id=None):
        nonlocal seq
        reads.append(after)
        ticker.now += 2000  # each page takes a while to send
        if len(reads) > limit:  # keeps this test finite if the stream never stops
            return []
        rows = []
        for _ in range(size):
            seq += 1
            rows.append((seq, Event(type="demo.tick", source="test", payload={})))
        return rows

    monkeypatch.setattr(stream_module, "events_after", endless_backlog)
    hub = stream_module.StreamHub(_idle_listener)
    slot = hub.reserve("cli")
    chunks = [
        c
        async for c in stream_module.event_stream(
            readapi_db,
            hub,
            slot,
            after=0,
            page_size=page_size,
            max_stream_s=3600,
            clock=ticker,
        )
    ]
    assert len(reads) <= 3, f"kept reading pages after the lifetime ran out ({len(reads)} reads)"
    ids = _ids(chunks)
    assert ids == list(range(1, len(ids) + 1)) and len(ids) % page_size == 0
    assert hub.slots_in_use == 0 and hub.subscribers == 0


async def test_stream_cut_during_a_long_backlog_resumes_with_nothing_missed_or_repeated(
    readapi_db, bus, listener
):
    sent = await publish_n(bus, 8)
    ticker = Ticker()
    hub = stream_module.StreamHub(listener)

    def opened(after, clock):
        return stream_module.event_stream(
            readapi_db,
            hub,
            hub.reserve("cli"),
            after=after,
            page_size=3,
            max_stream_s=3600,
            catchup_s=0.05,
            clock=clock,
        )

    # the lifetime runs out while the first page is being sent
    readings = iter([1000.0])
    first = [c async for c in opened(0, lambda: next(readings, 5000.0))]
    first_ids = _ids(first)
    assert first_ids == sent[:3]  # ended at the page boundary, not mid-page, not after all 8
    assert hub.slots_in_use == 0

    # reconnect from the last id received: the rest arrives once and in order
    second = []
    async for chunk in opened(first_ids[-1], ticker):
        second.append(chunk)
        if len(_ids(second)) == len(sent) - len(first_ids):
            break
    assert first_ids + _ids(second) == sent


def test_default_stream_lifetime_is_one_hour_and_client_cap_ten():
    from tars.readapi.stream import MAX_STREAM_LIFETIME_S, MAX_STREAMS_PER_CLIENT

    assert MAX_STREAM_LIFETIME_S == 3600 and MAX_STREAMS_PER_CLIENT == 10


async def test_one_client_cannot_use_every_stream(readapi_db, listener, auth):
    from tars.readapi.stream import MAX_STREAMS_PER_CLIENT
    from tests.readapi.conftest import OTHER_TOKEN, token_hash

    tokens = {"cli": __import__("hashlib").sha256(auth["Authorization"][7:].encode()).hexdigest()}
    tokens["other"] = token_hash(OTHER_TOKEN)
    app = create_app(readapi_db, listener, tokens, catchup_s=0.1)
    clients = [open_stream(app, auth) for _ in range(MAX_STREAMS_PER_CLIENT)]
    for c in clients:
        await c.__aenter__()
    try:
        async with open_stream(app, auth) as eleventh:
            assert eleventh.status == 429
            assert json.loads(eleventh.body) == {"error": "too_many_streams_for_client"}
        other = {"Authorization": f"Bearer {OTHER_TOKEN}"}
        async with open_stream(app, other) as ok:
            assert ok.status == 200
        # one of the first ten leaves: its client may open one again
        await clients.pop().__aexit__(None, None, None)
        await wait_until(lambda: app.state.hub.slots_in_use == MAX_STREAMS_PER_CLIENT - 1)
        async with open_stream(app, auth) as again:
            assert again.status == 200
    finally:
        for c in clients:
            await c.__aexit__(None, None, None)


# ---- the budget endpoint reads one snapshot


async def test_budgets_current_does_not_see_commits_made_between_its_reads(
    client, migrator, seeded_cycle, monkeypatch
):
    from datetime import UTC, datetime
    from decimal import Decimal

    from tars.readapi import app as app_module
    from tests.ledger.helpers import set_effective_spend

    real = app_module.cycle_spend_in

    async def commit_then_read(session, start):
        # a second connection commits settled spend after the endpoint's first reads
        await set_effective_spend(migrator, Decimal("50"), datetime(2031, 3, 10, 12, tzinfo=UTC))
        return await real(session, start)

    monkeypatch.setattr(app_module, "cycle_spend_in", commit_then_read)
    charging = (await client.get("/v1/budgets/current")).json()["charging"]
    assert Decimal(charging["effective_spend_usd"]) == 0
    assert Decimal(charging["spent_usd"]) == 0
    # a fresh request sees it
    monkeypatch.setattr(app_module, "cycle_spend_in", real)
    fresh = (await client.get("/v1/budgets/current")).json()["charging"]
    assert Decimal(fresh["effective_spend_usd"]) == 50
