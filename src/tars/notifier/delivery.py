"""Relaying alert events into notification rows, and sending the rows that are pending.

Both steps are safe to repeat. A row is written once per event (the unique `source_event_seq`
decides), and a send is counted before it is made, so a process that dies at any point
leaves a row that is either still pending with an honest attempt count or sent. The one
window that remains is a message accepted by the mail server before the row is marked sent:
after a restart that message is sent again, at most `MAX_ATTEMPTS` times in all.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy import select, text

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.core.models import NotificationRow
from tars.core.redaction import redact_text
from tars.notifier.render import MAX_VALUE_CHARS, render, safe_kind
from tars.notifier.smtp import SmtpDeliveryError

log = get_logger(__name__)

# Key of the session-level advisory lock that keeps delivery to one run at a time. The other
# advisory locks in the tree are the event-append lock (`tars.core.bus.EVENT_APPEND_LOCK`,
# 0x5441_5253_4556_0001) and name-hashed transaction locks in the credit monitor; this key
# differs from both.
DELIVERY_LOCK = 0x5441_5253_4E4F_0001
# A delivery lock held longer than this is reported (log, and one alert a day).
LOCK_WARN_AFTER = timedelta(minutes=10)
STUCK_ALERT_KIND = "notifier_delivery_stuck"
STUCK_ALERT_EVERY = timedelta(hours=24)
# Kept in `last_error` once a send ended with its outcome unknown (the message data was on the
# wire and the server's answer never came). A second unknown outcome closes the row, so such a
# message is resent at most once.
UNKNOWN_OUTCOME_NOTE = "an earlier attempt may have been delivered"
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


_ALERTS_AFTER = text(
    "SELECT seq, payload FROM events WHERE type = 'alert.raised' AND seq > :after"
    " ORDER BY seq LIMIT :limit"
)


async def _alert_events(db: Database, after: int, limit: int) -> list[tuple[int, dict[str, Any]]]:
    """The next alert events after `after`, oldest first. Only alert rows are read."""
    async with db.session() as session:
        rows = (await session.execute(_ALERTS_AFTER, {"after": after, "limit": limit})).all()
    return [(int(seq), payload) for seq, payload in rows]


async def relay_alerts(db: Database, bus: EventBus, *, page_size: int = 500) -> int:
    """One `pending` notification per `alert.raised` event after the last one relayed.
    Returns how many rows were inserted. The position is the highest `source_event_seq` in the
    table, so unrelated events never move it and a restart, or a second run at the same
    time, inserts nothing twice."""
    del bus  # alerts are read from the events table; the bus is part of the process wiring
    after = await _highest_relayed_seq(db) or 0
    inserted = 0
    while page := await _alert_events(db, after, page_size):
        async with db.session() as session:
            for seq, payload in page:
                row = await session.execute(
                    _INSERT_ALERT,
                    {
                        "kind": "alert:" + safe_kind(payload.get("kind")),
                        "payload": json.dumps(payload),
                        "seq": seq,
                    },
                )
                inserted += row.first() is not None
            await session.commit()
        after = page[-1][0]
    return inserted


async def _give_up_on_unfinished(db: Database) -> list[tuple[UUID, str, int]]:
    """Rows whose attempts ran out without a recorded outcome (the process kept dying
    between sending and marking) are closed as failed. Returns (id, kind, attempts) of each."""
    async with db.session() as session:
        rows = (
            await session.execute(
                text(
                    "UPDATE notifications SET delivery_status = 'failed',"
                    " last_error = coalesce(last_error, 'attempts used up without an outcome')"
                    " WHERE delivery_status = 'pending' AND attempts >= :max"
                    " RETURNING id, kind, attempts, last_error"
                ),
                {"max": MAX_ATTEMPTS},
            )
        ).all()
        await session.commit()
    return [(r[0], r[1], r[2]) for r in rows]


async def _pending(db: Database) -> list[NotificationRow]:
    stmt = (
        select(NotificationRow)
        .where(
            NotificationRow.delivery_status == "pending", NotificationRow.attempts < MAX_ATTEMPTS
        )
        .order_by(
            NotificationRow.source_event_seq.nulls_first(),
            NotificationRow.threshold,
            NotificationRow.id,
        )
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


async def _announce_failure(
    bus: EventBus, notification_id: UUID, kind: str, attempts: int, final: bool, error: str
) -> None:
    """The log line first, then the event; a failure to publish is logged and goes no further."""
    log.warning(
        "notifier.send_failed",
        notification_id=str(notification_id),
        kind=safe_kind(kind),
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
                    "notification_id": str(notification_id),
                    "kind": safe_kind(kind),
                    "attempts": attempts,
                    "final": final,
                    "error": error,
                },
            )
        )
    except Exception as publish_error:  # the failure is already recorded in the row and the log
        log.warning("notifier.event_not_published", error=describe_error(publish_error))


async def _record_failure(
    db: Database, bus: EventBus, row: NotificationRow, attempts: int, exc: BaseException
) -> None:
    error = _error_text(exc)
    unknown_now = isinstance(exc, SmtpDeliveryError) and exc.outcome_unknown
    unknown_before = UNKNOWN_OUTCOME_NOTE in (row.last_error or "")
    if unknown_now or unknown_before:
        error = f"{error}; {UNKNOWN_OUTCOME_NOTE}"
    async with db.session() as session:
        status = (
            await session.execute(
                text(
                    "UPDATE notifications SET last_error = :error,"
                    " delivery_status = CASE WHEN attempts >= :max OR :twice"
                    " THEN 'failed' ELSE 'pending' END"
                    " WHERE id = :id RETURNING delivery_status"
                ),
                {
                    "error": error,
                    "max": MAX_ATTEMPTS,
                    "twice": unknown_now and unknown_before,
                    "id": row.id,
                },
            )
        ).scalar_one()
        await session.commit()
    await _announce_failure(bus, row.id, row.kind, attempts, status == "failed", error)


@asynccontextmanager
async def _one_run_at_a_time(db: Database) -> AsyncIterator[bool]:
    """Yields whether this call holds the delivery lock. The lock belongs to a database
    session, so it is released by the unlock below or, if this process dies, when the
    server notices the connection is gone."""
    async with db.engine.connect() as conn:
        conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
        held = bool(
            (
                await conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": DELIVERY_LOCK})
            ).scalar_one()
        )
        try:
            yield held
        finally:
            if held:
                try:
                    await conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": DELIVERY_LOCK})
                except Exception:  # never hand a connection that may still hold the lock back
                    await conn.invalidate()
                    raise


async def deliver_pending(
    db: Database,
    sender: Sender,
    to_addr: str,
    bus: EventBus,
    *,
    line_order: Sequence[str] = (),
    lock_warn_after: timedelta = LOCK_WARN_AFTER,
) -> int:
    """Send each pending notification and mark it sent. A failure counts an attempt, stores
    the redacted error, logs `notifier.send_failed` and emits `notification.failed`; the fifth
    failed attempt closes the row as failed. A failure of the mail server ends the run (it is
    the same for every row), so an outage uses one attempt per run, not one per row; a message
    the server refuses for its own content fails alone. Only one run at a time proceeds; a
    second one returns 0 at once. Returns the number sent."""
    async with _one_run_at_a_time(db) as held:
        if not held:
            log.info("notifier.delivery_busy")
            await _report_if_stuck(db, bus, lock_warn_after)
            return 0
        return await _deliver(db, sender, to_addr, bus, line_order)


_LOCK_HOLDER_SINCE = text(
    "SELECT extract(epoch FROM now() - a.state_change) FROM pg_locks l"
    " JOIN pg_stat_activity a ON a.pid = l.pid"
    " WHERE l.locktype = 'advisory' AND l.granted AND l.objsubid = 1"
    " AND l.classid = :hi AND l.objid = :lo"
)
_STUCK_ALERT_RECENT = text(
    "SELECT 1 FROM events WHERE type = 'alert.raised' AND payload ->> 'kind' = :kind"
    " AND created_at > now() - make_interval(secs => :secs) LIMIT 1"
)


async def _report_if_stuck(db: Database, bus: EventBus, warn_after: timedelta) -> None:
    """Another run holds the delivery lock. When it has held it for longer than `warn_after`,
    log it and raise one alert per day. The holder's session is read from `pg_stat_activity`,
    which shows the notifier's own sessions to the notifier role; its last state change is
    when it took the lock, since the lock's connection does nothing else. Never raises."""
    try:
        async with db.session() as session:
            held_for = (
                (
                    await session.execute(
                        _LOCK_HOLDER_SINCE,
                        {"hi": DELIVERY_LOCK >> 32, "lo": DELIVERY_LOCK & 0xFFFFFFFF},
                    )
                )
                .scalars()
                .first()
            )
            if held_for is None or float(held_for) < warn_after.total_seconds():
                return
            recent = (
                await session.execute(
                    _STUCK_ALERT_RECENT,
                    {"kind": STUCK_ALERT_KIND, "secs": STUCK_ALERT_EVERY.total_seconds()},
                )
            ).first()
        log.warning("notifier.delivery_stuck", held_for_seconds=int(held_for))
        if recent is None:
            await bus.publish(
                Event(
                    type="alert.raised",
                    source=SOURCE,
                    payload={"kind": STUCK_ALERT_KIND, "held_for_seconds": str(int(held_for))},
                )
            )
    except Exception as exc:  # reporting must never stop the loop
        log.warning("notifier.delivery_stuck_check_failed", error=describe_error(exc))


async def _deliver(
    db: Database, sender: Sender, to_addr: str, bus: EventBus, line_order: Sequence[str]
) -> int:
    for notification_id, kind, attempts in await _give_up_on_unfinished(db):
        await _announce_failure(
            bus, notification_id, kind, attempts, True, "attempts used up without an outcome"
        )
    sent = 0
    for row in await _pending(db):
        attempts = await _count_attempt(db, row.id)
        if attempts is None:
            continue
        try:
            message = render(row, line_order)
        except Exception as exc:  # a row that cannot be rendered fails alone
            await _record_failure(db, bus, row, attempts, exc)
            continue
        try:
            await sender.send(message, to_addr)
        except Exception as exc:
            await _record_failure(db, bus, row, attempts, exc)
            if isinstance(exc, SmtpDeliveryError) and exc.row_specific:
                continue
            break
        await _mark_sent(db, row.id)
        sent += 1
    return sent
