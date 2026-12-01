"""Event bus: persist to PostgreSQL first, then fan out over Redis pub/sub.

PostgreSQL is the record; Redis only wakes up listeners, and carries only a sequence
number, never event content.

Ordering guarantee: an event with a lower `seq` is always committed before one with a
higher `seq`. Every insert into `events` goes through `EventBus.publish`, which takes an
advisory lock before the insert and holds it until commit, so a reader that advances a
cursor over `seq` can never skip an event that commits late.

A Redis failure is logged and the event stays persisted, so nothing is lost when Redis is
down or has been flushed.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from sqlalchemy import text

from tars.core.db import Database
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.core.models import EventRow
from tars.core.redaction import redact_obj

log = get_logger(__name__)

CHANNEL = "tars:events"

# Key of the advisory lock every event insert takes. Nothing else may use it.
EVENT_APPEND_LOCK = 0x5441_5253_4556_0001


class EventBus:
    def __init__(self, redis: Redis, db: Database) -> None:
        self._redis = redis
        self._db = db

    async def publish(self, event: Event) -> int:
        """Persist the event, then wake listeners. Returns the event's sequence number.

        The insert runs under a transaction-level advisory lock, held until commit, and the
        transaction contains nothing else. Publishers therefore commit one at a time, in
        the order they draw sequence numbers.
        """
        async with self._db.session() as session:
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:key)"), {"key": EVENT_APPEND_LOCK}
            )
            row = EventRow(
                id=event.id,
                v=event.v,
                type=event.type,
                source=event.source,
                payload=redact_obj(event.payload),
                run_id=event.run_id,
                trace_id=event.trace_id,
                created_at=event.created_at,
            )
            session.add(row)
            await session.flush()
            seq = row.seq
            await session.commit()

        try:
            # Only the sequence number goes through Redis: event content never does.
            await self._redis.publish(CHANNEL, str(seq))
        except (RedisConnectionError, RedisTimeoutError) as exc:
            log.warning("bus.redis_unavailable", seq=seq, error=type(exc).__name__)
        return seq

    async def wakeups(self) -> AsyncIterator[None]:
        """Yield once per message on the channel, without reading the message.

        The channel is a wake-up signal only. Anyone with Redis access can publish to it, so
        the content is ignored entirely: a malformed or forged message can do no more than
        cause an extra database read. Read events from PostgreSQL (`events_after`).
        """
        async for _ in self._messages():
            yield None

    async def _messages(self) -> AsyncIterator[bytes | str]:
        pubsub = self._redis.pubsub()
        async with pubsub:
            await pubsub.subscribe(CHANNEL)
            async for message in pubsub.listen():
                if message["type"] == "message":
                    yield message["data"]
