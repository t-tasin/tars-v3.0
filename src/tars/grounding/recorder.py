"""Persist each grounding check result and announce it on the event bus."""

from __future__ import annotations

from uuid import UUID

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.events import Event
from tars.core.models import GroundingCheckRow
from tars.core.redaction import redact_obj, redact_text
from tars.grounding.citations import CheckResult

SOURCE = "grounding"

__all__ = ["SOURCE", "CheckResult", "GroundingRecorder"]


class GroundingRecorder:
    def __init__(self, db: Database, bus: EventBus) -> None:
        self._db = db
        self._bus = bus

    async def record(
        self, run_id: UUID | None, output_ref: str, attempt: int, result: CheckResult
    ) -> None:
        """Write one `grounding_checks` row, then emit `grounding.check_recorded`.

        Stored text passes through redaction. The event carries the verdict, the check type
        and the attempt number, not the detail.
        """
        if attempt < 1:
            raise ValueError("attempt starts at 1")
        async with self._db.session() as session:
            session.add(
                GroundingCheckRow(
                    run_id=run_id,
                    output_ref=redact_text(output_ref),
                    check_type=result.check_type,
                    passed=result.passed,
                    detail=redact_obj(result.detail),
                    attempt=attempt,
                )
            )
            await session.commit()
        await self._bus.publish(
            Event(
                type="grounding.check_recorded",
                source=SOURCE,
                run_id=run_id,
                payload={
                    "check_type": result.check_type,
                    "passed": result.passed,
                    "attempt": attempt,
                    "output_ref": output_ref,
                },
            )
        )
