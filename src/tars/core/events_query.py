"""Read-side queries over the `events` table."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select

from tars.core.db import Database
from tars.core.events import Event
from tars.core.models import EventRow


def _to_event(row: EventRow) -> Event:
    return Event(
        v=row.v,
        id=row.id,
        type=row.type,
        source=row.source,
        payload=row.payload,
        run_id=row.run_id,
        trace_id=row.trace_id,
        created_at=row.created_at,
    )


async def events_after(
    db: Database,
    after_seq: int | None,
    limit: int = 500,
    run_id: UUID | None = None,
) -> list[tuple[int, Event]]:
    """Events with a sequence greater than `after_seq` (all when None), oldest first."""
    stmt = select(EventRow).order_by(EventRow.seq).limit(limit)
    if after_seq is not None:
        stmt = stmt.where(EventRow.seq > after_seq)
    if run_id is not None:
        stmt = stmt.where(EventRow.run_id == run_id)
    async with db.session() as session:
        rows = (await session.execute(stmt)).scalars().all()
    return [(row.seq, _to_event(row)) for row in rows]
