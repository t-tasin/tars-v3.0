"""The in-flight form of an event, field for field the `events` row without its sequence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from tars.tracing import current_trace_id


def _now() -> datetime:
    return datetime.now(UTC)


class Event(BaseModel):
    v: Literal[1] = 1
    id: UUID = Field(default_factory=uuid4)
    type: str
    source: str
    payload: dict[str, Any]
    run_id: UUID | None = None
    trace_id: str = Field(default_factory=current_trace_id, pattern=r"^[0-9a-f]{32}$")
    created_at: datetime = Field(default_factory=_now)
