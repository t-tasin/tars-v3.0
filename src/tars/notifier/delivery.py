"""Relaying alert events into notification rows, and sending the rows that are pending.

Both steps are safe to repeat. A row is written once per event (the unique `source_event_seq`
decides), and a send is counted before it is made, so a process that dies at any point
leaves a row that is either still pending with an honest attempt count or sent. The one
window that remains is a message accepted by the mail server before the row is marked sent:
after a restart that message is sent again, at most `MAX_ATTEMPTS` times in all.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Protocol
from uuid import UUID

from sqlalchemy import select, text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.logging import get_logger
from tars.core.models import NotificationRow
from tars.core.redaction import redact_text
from tars.notifier.render import MAX_VALUE_CHARS, render, safe_kind
from tars.notifier.smtp import SmtpDeliveryError

log = get_logger(__name__)

MAX_ATTEMPTS = 5
BATCH_SIZE = 50
SOURCE = "notifier"

_INSERT_ALERT = text(
    "INSERT INTO notifications(kind, payload, source_event_seq)"
    " VALUES (:kind, CAST(:payload AS jsonb), :seq)"
    " ON CONFLICT (source_event_seq) DO NOTHING RETURNING id"
)


class Sender(Protocol):
    async def send(self, msg: EmailMessage, to_addr: str) -> None: ...


async def _highest_relayed_seq(db: Database) -> int | None:
    async with db.session() as session:
        return (
            await session.execute(text("SELECT max(source_event_seq) FROM notifications"))
        ).scalar_one()


async def relay_alerts(db: Database, bus: EventBus, *, page_size: int = 500) -> int:
    """One `pending` notification per `alert.raised` event after the last one relayed.
    Returns how many rows were inserted. The position is the highest `source_event_seq` in the
    table, so a restart, or a second run at the same time, inserts nothing twice."""
    del bus  # alerts are read from the events table; the bus is part of the process wiring
    after = await _highest_relayed_seq(db)
    inserted = 0
    while page := await events_after(db, after, limit=page_size):
        async with db.session() as session:
            for seq, event in page:
                if event.type != "alert.raised":
                    continue
                row = await session.execute(
                    _INSERT_ALERT,
                    {
                        "kind": "alert:" + safe_kind(event.payload.get("kind")),
                        "payload": json.dumps(event.payload),
                        "seq": seq,
                    },
                )
                inserted += row.first() is not None
            await session.commit()
        after = page[-1][0]
    return inserted


async def _give_up_on_unfinished(db: Database) -> None:
    """Rows whose attempts ran out without a recorded outcome (the process kept dying
    between sending and marking) are closed as failed."""
    async with db.session() as session:
        await session.execute(
            text(
                "UPDATE notifications SET delivery_status = 'failed',"
                " last_error = coalesce(last_error, 'attempts used up without an outcome')"
                " WHERE delivery_status = 'pending' AND attempts >= :max"
            ),
            {"max": MAX_ATTEMPTS},
        )
        await session.commit()


async def _pending(db: Database) -> list[NotificationRow]:
    stmt = (
        select(NotificationRow)
        .where(
            NotificationRow.delivery_status == "pending", NotificationRow.attempts < MAX_ATTEMPTS
        )
        .order_by(NotificationRow.source_event_seq.nulls_first(), NotificationRow.id)
        .limit(BATCH_SIZE)
    )
    async with db.session() as session:
        return list((await session.execute(stmt)).scalars().all())


async def _count_attempt(db: Database, notification_id: UUID) -> int | None:
    """Record that a send is about to be made. None when the row is no longer pending."""
    async with db.session() as session:
        found = (
            await session.execute(
                text(
                    "UPDATE notifications SET attempts = attempts + 1"
                    " WHERE id = :id AND delivery_status = 'pending' RETURNING attempts"
                ),
                {"id": notification_id},
            )
        ).first()
        await session.commit()
    return None if found is None else int(found[0])


async def _mark_sent(db: Database, notification_id: UUID) -> None:
    async with db.session() as session:
        await session.execute(
            text(
                "UPDATE notifications SET delivery_status = 'sent', sent_at = :now"
                " WHERE id = :id AND delivery_status = 'pending'"
            ),
            {"id": notification_id, "now": datetime.now(UTC)},
        )
        await session.commit()


def _error_text(exc: BaseException) -> str:
    """What may be stored and logged about a failure: our own safe description for a send
    error, the class name alone for anything else."""
    if isinstance(exc, SmtpDeliveryError):
        return redact_text(f"{type(exc).__name__}: {exc}")[:MAX_VALUE_CHARS]
    return describe_error(exc)


async def _record_failure(
    db: Database, bus: EventBus, row: NotificationRow, attempts: int, exc: BaseException
) -> None:
    error = _error_text(exc)
    async with db.session() as session:
        status = (
            await session.execute(
                text(
                    "UPDATE notifications SET last_error = :error,"
                    " delivery_status = CASE WHEN attempts >= :max THEN 'failed' ELSE 'pending' END"
                    " WHERE id = :id RETURNING delivery_status"
                ),
                {"error": error, "max": MAX_ATTEMPTS, "id": row.id},
            )
        ).scalar_one()
        await session.commit()
    final = status == "failed"
    log.warning(
        "notifier.send_failed",
        notification_id=str(row.id),
        kind=safe_kind(row.kind),
        attempts=attempts,
        final=final,
        error=error,
    )
    try:
        await bus.publish(
            Event(
                type="notification.failed",
                source=SOURCE,
                payload={
                    "notification_id": str(row.id),
                    "kind": safe_kind(row.kind),
                    "attempts": attempts,
                    "final": final,
                    "error": error,
                },
            )
        )
    except Exception as publish_error:  # the failure is already recorded in the row and the log
        log.warning("notifier.event_not_published", error=describe_error(publish_error))


async def deliver_pending(db: Database, sender: Sender, to_addr: str, bus: EventBus) -> int:
    """Send each pending notification and mark it sent. A failure counts an attempt, stores
    the redacted error, logs `notifier.send_failed` and emits `notification.failed`; the fifth
    failed attempt closes the row as failed. A failed send ends the run (the mail server is
    the same for every row), so an outage uses one attempt per run, not one per row.
    Returns the number sent."""
    await _give_up_on_unfinished(db)
    sent = 0
    for row in await _pending(db):
        attempts = await _count_attempt(db, row.id)
        if attempts is None:
            continue
        try:
            message = render(row)
        except Exception as exc:  # a row that cannot be rendered fails alone
            await _record_failure(db, bus, row, attempts, exc)
            continue
        try:
            await sender.send(message, to_addr)
        except Exception as exc:
            await _record_failure(db, bus, row, attempts, exc)
            break
        await _mark_sent(db, row.id)
        sent += 1
    return sent
