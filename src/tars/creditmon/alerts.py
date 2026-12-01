"""Alerts are `alert.raised` events and nothing more: the notifier turns each one into a message.

A repeated alert (a daily reminder) is kept from repeating by reading the events table for a
recent alert of the same kind and subject, so the check survives a restart.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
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


async def alert_raised_since(
    db: Database, kind: str, since: datetime, subject: dict[str, str] | None = None
) -> bool:
    """Whether an alert of this kind (and whose payload holds every `subject` pair) was
    recorded after `since`."""
    async with db.session() as session:
        row = (
            await session.execute(
                text(
                    "SELECT 1 FROM events WHERE type = 'alert.raised'"
                    " AND payload ->> 'kind' = :kind AND created_at > :since"
                    " AND payload @> CAST(:subject AS jsonb) LIMIT 1"
                ),
                {"kind": kind, "since": since, "subject": json.dumps(subject or {})},
            )
        ).first()
    return row is not None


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
    if await alert_raised_since(db, kind, now - REPEAT_AFTER, subject):
        return False
    await raise_alert(bus, kind, payload, created_at=now)
    return True
