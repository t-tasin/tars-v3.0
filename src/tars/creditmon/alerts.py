"""Alerts are `alert.raised` events and nothing more: the notifier turns each one into a message.

A repeated alert (a daily reminder) is kept from repeating by reading the events table for a
recent alert of the same kind and subject, so the check survives a restart.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.events import Event

SOURCE = "creditmon"
REPEAT_AFTER = timedelta(hours=24)


async def raise_alert(
    bus: EventBus, kind: str, payload: dict[str, Any], *, created_at: datetime | None = None
) -> int:
    """Publish one `alert.raised` event. `created_at` is the caller's clock, so that a repeat
    check made on the same clock sees this event as recent."""
    extra = {} if created_at is None else {"created_at": created_at}
    return await bus.publish(
        Event(type="alert.raised", source=SOURCE, payload={"kind": kind, **payload}, **extra)
    )


# Advisory locks in use in this database. The lock functions have two forms that never
# conflict with each other: one 64-bit key, and a pair of 32-bit keys.
#   - one 64-bit key `EVENT_APPEND_LOCK` (tars.core.bus): taken by every event insert.
#   - pair (`LOCK_CLASS`, hashtext(name)) below: the credit monitor's check-then-emit locks.
# The pair form can therefore never be the bus's lock, whatever the name hashes to.
LOCK_CLASS = 0x5441_5253  # "TARS"


@asynccontextmanager
async def exclusive(db: Database, name: str) -> AsyncIterator[None]:
    """Hold a database-wide lock named `name` for the block, so that a check followed by an
    insert cannot be interleaved with the same pair in another process. The lock lives in its
    own transaction, separate from whatever the block does, and is released at the end."""
    async with db.session() as session:
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:cls, hashtext(:name))"),
            {"cls": LOCK_CLASS, "name": name},
        )
        try:
            yield
        finally:
            await session.rollback()


async def event_recorded(
    db: Database, event_type: str, since: datetime, subset: dict[str, Any] | None = None
) -> bool:
    """Whether an event of this type, whose payload holds every pair of `subset`, was
    recorded after `since`."""
    async with db.session() as session:
        row = (
            await session.execute(
                text(
                    "SELECT 1 FROM events WHERE type = :type AND created_at > :since"
                    " AND payload @> CAST(:subset AS jsonb) LIMIT 1"
                ),
                {"type": event_type, "since": since, "subset": json.dumps(subset or {})},
            )
        ).first()
    return row is not None


async def alert_raised_since(
    db: Database, kind: str, since: datetime, subject: dict[str, str] | None = None
) -> bool:
    """Whether an alert of this kind (and whose payload holds every `subject` pair) was
    recorded after `since`."""
    return await event_recorded(db, "alert.raised", since, {**(subject or {}), "kind": kind})


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


async def raise_alert_once(
    db: Database, bus: EventBus, kind: str, payload: dict[str, Any], *, now: datetime
) -> bool:
    """Raise the alert unless an alert of this kind with exactly these payload values was
    ever recorded. A payload that differs (a revised amount) is a new alert."""
    lock = f"alert-once:{kind}:{json.dumps(payload, sort_keys=True)}"
    async with exclusive(db, lock):
        if await alert_raised_since(db, kind, _EPOCH, payload):
            return False
        await raise_alert(bus, kind, payload, created_at=now)
        return True


async def raise_alert_daily(
    db: Database,
    bus: EventBus,
    kind: str,
    payload: dict[str, Any],
    *,
    now: datetime,
    subject: dict[str, str] | None = None,
) -> bool:
    """Raise the alert unless one of the same kind and subject was raised in the last 24 hours.
    Returns whether one was raised."""
    lock = f"alert:{kind}:{json.dumps(subject or {}, sort_keys=True)}"
    async with exclusive(db, lock):
        if await alert_raised_since(db, kind, now - REPEAT_AFTER, subject):
            return False
        await raise_alert(bus, kind, payload, created_at=now)
        return True
