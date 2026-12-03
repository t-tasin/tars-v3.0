"""The live event stream: Server-Sent Events replayed from PostgreSQL, then kept live.

PostgreSQL is the record. A stream is a cursor over the `events` table that only moves
forward: it sends everything after the cursor, then waits and sends what arrived. Redis
only says "something new was written": one listener per process (the `StreamHub`) turns that
into a wake-up flag for every open stream, and loads no rows. Each stream then reads the table
from its own cursor, so a wake-up only makes it read sooner. The stream also looks at the
table on a timer, so an event is delivered even if the live bus was down, restarted or missed
the message, and because the cursor only advances past what was sent, nothing is sent twice.

A client that reconnects sends `Last-Event-ID: <seq>` and gets everything after that
sequence number from the table, then continues live, with no gap and no duplicate. An id
beyond the end of the log is refused (the log was reset); the client should reload its state
and connect without the header.

The cursor relies on the rule that an event with a lower sequence number is committed before
one with a higher number; every insert goes through `EventBus.publish`, which enforces it.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import UUID

from sqlalchemy import text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.logging import get_logger
from tars.core.redaction import redact_text
from tars.readapi.encode import dumps

log = get_logger(__name__)

# One item per wake-up; the items themselves are ignored.
BusListener = Callable[[], AsyncIterator[Any]]

LISTENER_RETRY_S = 1.0
MAX_STREAMS = 100
MAX_STREAMS_PER_CLIENT = 10
MAX_STREAM_LIFETIME_S = 3600.0
RETRY_AFTER_S = 5

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


async def tail_seq(db: Database) -> int:
    """The highest sequence number written so far (0 when there are no events)."""
    async with db.session() as session:
        return (
            await session.execute(text("SELECT coalesce(max(seq), 0) FROM events"))
        ).scalar_one()


def bus_listener(bus: EventBus) -> BusListener:
    """The live bus as a listener: one item each time something was written."""
    return bus.wakeups


class TooManyStreams(Exception):
    """No place for another stream (`per_client` says which limit was hit)."""

    def __init__(self, per_client: bool) -> None:
        self.per_client = per_client


class Slot:
    """One of the limited places for concurrent streams; releasing twice is harmless."""

    def __init__(self, hub: StreamHub, client: str) -> None:
        self._hub: StreamHub | None = hub
        self._client = client

    def release(self) -> None:
        if self._hub is not None:
            hub, self._hub = self._hub, None
            hub._slots -= 1
            hub._per_client[self._client] -= 1
            if hub._per_client[self._client] <= 0:
                del hub._per_client[self._client]


class StreamHub:
    """One listener for the whole process, fanned out to every open stream.

    A stream subscribes to get a flag that is set on each wake-up. A flag cannot grow or
    block, so a stream that reads slowly (or not at all) costs the others nothing; it simply
    finds the flag set when it next looks. The listener runs only while someone is subscribed,
    and is started again if its task ends for any reason.
    """

    def __init__(
        self,
        listener: BusListener,
        *,
        max_streams: int = MAX_STREAMS,
        max_per_client: int = MAX_STREAMS_PER_CLIENT,
        retry_s: float = LISTENER_RETRY_S,
    ) -> None:
        self._listener = listener
        self._max = max_streams
        self._max_per_client = max_per_client
        self._retry_s = retry_s
        self._flags: set[asyncio.Event] = set()
        self._pump: asyncio.Task[None] | None = None
        self._slots = 0
        self._per_client: dict[str, int] = {}

    @property
    def subscribers(self) -> int:
        return len(self._flags)

    @property
    def slots_in_use(self) -> int:
        return self._slots

    def reserve(self, client: str) -> Slot:
        """A place for one more stream of `client`, or `TooManyStreams`."""
        if self._per_client.get(client, 0) >= self._max_per_client:
            raise TooManyStreams(per_client=True)
        if self._slots >= self._max:
            raise TooManyStreams(per_client=False)
        self._slots += 1
        self._per_client[client] = self._per_client.get(client, 0) + 1
        return Slot(self, client)

    def _start_pump(self) -> None:
        self._pump = asyncio.create_task(self._run())
        self._pump.add_done_callback(self._pump_ended)

    def subscribe(self) -> asyncio.Event:
        flag = asyncio.Event()
        self._flags.add(flag)
        if self._pump is None or self._pump.done():
            self._start_pump()
        return flag

    async def unsubscribe(self, flag: asyncio.Event) -> None:
        self._flags.discard(flag)
        if not self._flags and self._pump is not None:
            pump, self._pump = self._pump, None
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

    def _pump_ended(self, task: asyncio.Task[None]) -> None:
        """The listener task ended while streams still need it (when the hub itself stops it,
        it has already let go of the task): say so once and start a new one shortly."""
        if task is not self._pump:
            return
        error = None if task.cancelled() else task.exception()
        log.warning(
            "readapi.stream_listener_task_died",
            error=describe_error(error) if error is not None else "cancelled",
        )
        self._pump = None
        if self._flags:
            asyncio.get_running_loop().call_later(self._retry_s, self._restart_pump)

    def _restart_pump(self) -> None:
        if self._flags and (self._pump is None or self._pump.done()):
            self._start_pump()

    def _wake_all(self) -> None:
        for flag in self._flags:
            flag.set()

    async def _run(self) -> None:
        """Listen, wake every stream on each message, and start again if the bus fails.
        One warning when the bus goes down and one note when it is back, however many
        streams are open or how long it stays down."""
        down = False
        while True:
            self._wake_all()  # whatever was missed while not listening is read now
            try:
                async for _ in self._listener():
                    if down:
                        log.info("readapi.stream_listener_recovered")
                        down = False
                    self._wake_all()
            except Exception as exc:
                if not down:
                    log.warning("readapi.stream_listener_down", error=describe_error(exc))
                    down = True
            await asyncio.sleep(self._retry_s)


def event_field(value: str) -> str:
    """A value for the `event:` line: redacted, then reduced to a safe character set so it
    cannot add fields or lines to the stream."""
    return _UNSAFE.sub("_", redact_text(value))[:128] or "_"


def format_event(seq: int, event: Event) -> str:
    """One SSE message: the versioned envelope, redacted."""
    data = dumps(
        {
            "v": 1,
            "seq": seq,
            "id": event.id,
            "type": event.type,
            "source": event.source,
            "run_id": event.run_id,
            "trace_id": event.trace_id,
            "created_at": event.created_at,
            "payload": event.payload,
        }
    )
    return f"id: {int(seq)}\nevent: {event_field(event.type)}\ndata: {data}\n\n"


async def event_stream(
    db: Database,
    hub: StreamHub,
    slot: Slot,
    *,
    after: int | None,
    run_id: UUID | None = None,
    heartbeat_s: float = 15.0,
    catchup_s: float = 5.0,
    page_size: int = 500,
    max_stream_s: float = MAX_STREAM_LIFETIME_S,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[str]:
    """SSE text chunks. `after` is the cursor to resume from; None means "from now".

    After `max_stream_s` the stream ends cleanly, so a client that leaked or stalled lets go
    and reconnects with `Last-Event-ID`. The limit is checked between pages, never inside one:
    a page that was started is sent whole, so the last id the client saw is the point to resume
    from. When the client is caught up, that is everything already written; when it is still
    working through a backlog (a slow client, or events written as fast as they are read),
    the stream ends after the page it was sending and the rest is sent on the next connection."""
    wake = hub.subscribe()
    started = clock()
    try:
        cursor = await tail_seq(db) if after is None else after
        yield ": stream open\n\n"
        last_write = time.monotonic()
        while True:
            wake.clear()
            while True:
                rows = await events_after(db, cursor, page_size, run_id)
                for seq, event in rows:
                    cursor = seq
                    yield format_event(seq, event)
                    last_write = time.monotonic()
                if len(rows) < page_size:
                    break
                if clock() - started >= max_stream_s:
                    return  # still behind, but out of time: resume from the last id sent
            if clock() - started >= max_stream_s:
                return
            idle = time.monotonic() - last_write
            if idle >= heartbeat_s:
                yield ": heartbeat\n\n"
                last_write = time.monotonic()
                idle = 0.0
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), min(catchup_s, heartbeat_s - idle))
    finally:
        slot.release()
        await asyncio.shield(hub.unsubscribe(wake))
