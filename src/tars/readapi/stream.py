"""The live event stream: Server-Sent Events replayed from PostgreSQL, then kept live.

PostgreSQL is the record. A stream is a cursor over the `events` table that only moves
forward: it sends everything after the cursor, then waits and sends what arrived. Redis
(through the listener) only says "something new was written", so the stream reads sooner;
the listener's content is never trusted or sent. Because the stream also looks at the table
on a timer, an event is delivered even if the live bus was down, restarted or missed the
message, and because the cursor only advances past what was sent, nothing is sent twice.

A client that reconnects sends `Last-Event-ID: <seq>` and gets everything after that
sequence number from the table, then continues live, with no gap and no duplicate.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from uuid import UUID

from sqlalchemy import text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.logging import get_logger
from tars.readapi.encode import dumps

log = get_logger(__name__)

BusListener = Callable[[], AsyncIterator[tuple[int, Event]]]

LISTENER_RETRY_S = 1.0


async def tail_seq(db: Database) -> int:
    """The highest sequence number written so far (0 when there are no events)."""
    async with db.session() as session:
        return (
            await session.execute(text("SELECT coalesce(max(seq), 0) FROM events"))
        ).scalar_one()


def bus_listener(bus: EventBus, db: Database, page_size: int = 500) -> BusListener:
    """A listener over the live bus: yields each event written after the listener started,
    in order, whenever the bus wakes it."""

    async def listen() -> AsyncIterator[tuple[int, Event]]:
        cursor = await tail_seq(db)
        async for _ in bus.wakeups():
            while True:
                rows = await events_after(db, cursor, page_size)
                for seq, event in rows:
                    cursor = seq
                    yield seq, event
                if len(rows) < page_size:
                    break

    return listen


def sanitize_line(value: str) -> str:
    """A value that is safe on a single SSE field line."""
    return value.replace("\r", " ").replace("\n", " ")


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
    return f"id: {seq}\nevent: {sanitize_line(event.type)}\ndata: {data}\n\n"


async def _pump(listener: BusListener, wake: asyncio.Event) -> None:
    """Turn every live event into a wake-up; restart the listener if it fails or ends."""
    while True:
        try:
            async for _ in listener():
                wake.set()
        except Exception as exc:
            log.warning("readapi.stream_listener_failed", error=describe_error(exc))
        await asyncio.sleep(LISTENER_RETRY_S)


async def event_stream(
    db: Database,
    listener: BusListener,
    *,
    after: int | None,
    run_id: UUID | None = None,
    heartbeat_s: float = 15.0,
    catchup_s: float = 5.0,
    page_size: int = 500,
) -> AsyncIterator[str]:
    """SSE text chunks. `after` is the cursor to resume from; None means "from now"."""
    wake = asyncio.Event()
    pump = asyncio.create_task(_pump(listener, wake))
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
            idle = time.monotonic() - last_write
            if idle >= heartbeat_s:
                yield ": heartbeat\n\n"
                last_write = time.monotonic()
                idle = 0.0
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), min(catchup_s, heartbeat_s - idle))
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
