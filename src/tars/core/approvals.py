"""Approval engine: the single place that creates, decides and expires approval records.

Outbound or irreversible actions may only proceed after a recorded approval. Surfaces call
this engine rather than writing `approvals` rows themselves.

Which database role runs a method is part of the design. A pipeline process builds the
engine on its own role and may only call `request`: row-level security lets that role
insert pending rows and nothing else. `grant`, `deny` and `expire_stale` are called only
by the control service, whose role is the only one allowed to update approvals.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select, update

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.events import Event
from tars.core.models import ApprovalRow

SOURCE = "approval_engine"

ApprovalStatus = Literal["pending", "granted", "denied", "expired"]


class ApprovalNotFoundError(Exception):
    """Raised when an approval id does not exist."""


class ApprovalNotPendingError(Exception):
    """Raised by `grant` and `deny` when the approval is already decided, or its TTL has
    lapsed even though no sweep has marked it expired yet.
    """


class ApprovalRequest(BaseModel):
    """An approval as the engine hands it out; the same fields as the `approvals` row."""

    id: UUID
    action: str
    tier: str
    subject: str
    status: ApprovalStatus
    expires_at: datetime | None
    decided_at: datetime | None
    decided_by: str | None
    run_id: UUID | None
    requested_by: str
    created_at: datetime

    @classmethod
    def from_row(cls, row: ApprovalRow) -> ApprovalRequest:
        return cls.model_validate(row, from_attributes=True)


def _now() -> datetime:
    return datetime.now(UTC)


class ApprovalEngine:
    def __init__(self, db: Database, bus: EventBus) -> None:
        self._db = db
        self._bus = bus

    async def request(
        self,
        action: str,
        tier: str,
        subject: str,
        ttl: timedelta,
        requested_by: str,
        run_id: UUID | None = None,
    ) -> ApprovalRequest:
        """Record a pending approval that lapses after `ttl`. Inserts nothing but `pending`."""
        async with self._db.session() as session:
            row = ApprovalRow(
                action=action,
                tier=tier,
                subject=subject,
                status="pending",
                expires_at=_now() + ttl,
                run_id=run_id,
                requested_by=requested_by,
            )
            session.add(row)
            await session.flush()
            approval = ApprovalRequest.from_row(row)
            await session.commit()

        await self._publish("approval.requested", approval)
        return approval

    async def grant(self, approval_id: UUID, decided_by: str) -> ApprovalRequest:
        return await self._decide(approval_id, decided_by, "granted")

    async def deny(self, approval_id: UUID, decided_by: str) -> ApprovalRequest:
        return await self._decide(approval_id, decided_by, "denied")

    async def _decide(
        self, approval_id: UUID, decided_by: str, status: Literal["granted", "denied"]
    ) -> ApprovalRequest:
        now = _now()
        # One conditional UPDATE decides atomically: two racing deciders cannot both win,
        # and a lapsed TTL blocks the decision whether or not a sweep has run.
        stmt = (
            update(ApprovalRow)
            .where(
                ApprovalRow.id == approval_id,
                ApprovalRow.status == "pending",
                (ApprovalRow.expires_at.is_(None)) | (ApprovalRow.expires_at > now),
            )
            .values(status=status, decided_at=now, decided_by=decided_by)
            .returning(ApprovalRow)
        )
        async with self._db.session() as session:
            row = (await session.execute(stmt)).scalars().one_or_none()
            if row is None:
                existing = await session.get(ApprovalRow, approval_id)
                if existing is None:
                    raise ApprovalNotFoundError(str(approval_id))
                if existing.status != "pending":
                    raise ApprovalNotPendingError(
                        f"approval {approval_id} is already {existing.status}"
                    )
                raise ApprovalNotPendingError(f"approval {approval_id} has expired")
            approval = ApprovalRequest.from_row(row)
            await session.commit()

        await self._publish(f"approval.{status}", approval)
        return approval

    async def get(self, approval_id: UUID) -> ApprovalRequest | None:
        async with self._db.session() as session:
            row = await session.get(ApprovalRow, approval_id)
            return ApprovalRequest.from_row(row) if row is not None else None

    async def list_pending(self) -> list[ApprovalRequest]:
        """Pending approvals whose TTL has not lapsed, oldest first."""
        stmt = (
            select(ApprovalRow)
            .where(ApprovalRow.status == "pending", ApprovalRow.expires_at > _now())
            .order_by(ApprovalRow.created_at)
        )
        async with self._db.session() as session:
            rows = (await session.execute(stmt)).scalars().all()
            return [ApprovalRequest.from_row(row) for row in rows]

    async def expire_stale(self) -> list[ApprovalRequest]:
        """Mark pending approvals past their TTL as expired and return them."""
        stmt = (
            update(ApprovalRow)
            .where(ApprovalRow.status == "pending", ApprovalRow.expires_at <= _now())
            .values(status="expired")
            .returning(ApprovalRow)
        )
        async with self._db.session() as session:
            rows = (await session.execute(stmt)).scalars().all()
            expired = sorted(
                (ApprovalRequest.from_row(row) for row in rows), key=lambda a: a.created_at
            )
            await session.commit()

        for approval in expired:
            await self._publish("approval.expired", approval)
        return expired

    async def _publish(self, event_type: str, approval: ApprovalRequest) -> None:
        await self._bus.publish(
            Event(
                type=event_type,
                source=SOURCE,
                run_id=approval.run_id,
                payload={
                    "approval_id": str(approval.id),
                    "action": approval.action,
                    "tier": approval.tier,
                },
            )
        )
