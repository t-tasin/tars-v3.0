"""Event bus: persist to PostgreSQL first, then fan out over Redis pub/sub.

PostgreSQL is the record; Redis only wakes up listeners. A Redis failure is logged and the
event stays persisted, so nothing is lost when Redis is down or has been flushed.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from tars.core.db import Database
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.core.models import EventRow

log = get_logger(__name__)

CHANNEL = "tars:events"


class EventBus:
    def __init__(self, redis: Redis, db: Database) -> None:
        self._redis = redis
        self._db = db

    async def publish(self, event: Event) -> int:
        """Persist the event, then publish it. Returns the event's sequence number."""
        async with self._db.session() as session:
            row = EventRow(
                id=event.id,
                v=event.v,
                type=event.type,
                source=event.source,
                payload=event.payload,
                run_id=event.run_id,
                trace_id=event.trace_id,
                created_at=event.created_at,
            )
            session.add(row)
            await session.flush()
            seq = row.seq
            await session.commit()

        envelope = json.dumps({"seq": seq, "event": event.model_dump(mode="json")})
        try:
            await self._redis.publish(CHANNEL, envelope)
        except (RedisConnectionError, RedisTimeoutError) as exc:
            log.warning("bus.redis_unavailable", seq=seq, error=type(exc).__name__)
        return seq

    async def listen(self) -> AsyncIterator[tuple[int, Event]]:
        """Yield `(seq, event)` for every message seen on the channel while listening.

        What this yields is UNAUTHENTICATED: anyone with Redis access can publish to the
        channel, so the content is only a hint and must never be acted on. Use it as a
        wake-up signal and read the event from PostgreSQL (`events_after`). A malformed
        message raises, ending the iteration.
        """
        async for message in self._messages():
            envelope = json.loads(message)
            yield envelope["seq"], Event.model_validate(envelope["event"])

    async def wakeups(self) -> AsyncIterator[None]:
        """Yield once per message on the channel, without reading the message.

        This is the safe way to consume the channel: the content is ignored entirely, so a
        malformed or forged message can do no more than cause an extra database read.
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
