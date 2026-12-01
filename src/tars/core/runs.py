"""Run recorder: writes `runs` and `run_stages` rows and emits the matching events."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID, uuid4

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode, Tracer
from sqlalchemy import func, select, update

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.models import LlmCallRow, RunRow, RunStageRow
from tars.tracing.current import ensure_trace_id

SOURCE = "run_recorder"

RunOutcome = Literal["succeeded", "failed", "stopped"]


class RunNotActiveError(Exception):
    """Raised when finishing a run that does not exist or is no longer running."""


class RunRecorder:
    def __init__(self, db: Database, bus: EventBus, tracer: Tracer | None = None) -> None:
        self._db = db
        self._bus = bus
        self._tracer = tracer or trace.get_tracer(__name__)

    async def start_run(
        self,
        agent: str,
        kind: str,
        subject_ref: str | None = None,
        config_hash: str | None = None,
    ) -> UUID:
        """Write a `running` run row and emit `run.started`; return the run id."""
        run_id = uuid4()
        async with self._db.session() as session:
            session.add(
                RunRow(
                    id=run_id,
                    agent=agent,
                    kind=kind,
                    subject_ref=subject_ref,
                    status="running",
                    config_hash=config_hash,
                )
            )
            await session.commit()
        await self._emit("run.started", run_id, {"agent": agent, "kind": kind})
        return run_id

    @asynccontextmanager
    async def stage(self, run_id: UUID, name: str) -> AsyncIterator[None]:
        """Record one named stage of a run around the `async with` block.

        The stage row is `running` while the block executes and ends `succeeded`, or
        `failed` with the exception's class name as the stop reason (the exception then
        propagates). Both transitions emit an event carrying the stage's trace id.
        """
        stage_id = uuid4()
        with (
            self._tracer.start_as_current_span(
                f"stage {name}",
                attributes={"tars.run_id": str(run_id), "tars.stage": name},
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
            ensure_trace_id() as trace_id,
        ):
            async with self._db.session() as session:
                session.add(
                    RunStageRow(
                        id=stage_id,
                        run_id=run_id,
                        stage=name,
                        status="running",
                        trace_id=trace_id,
                    )
                )
                await session.commit()
            await self._emit("run.stage_started", run_id, {"stage": name}, trace_id)

            status, stop_reason = "succeeded", None
            try:
                yield
            except BaseException as exc:
                status, stop_reason = "failed", describe_error(exc)
                span.set_status(Status(StatusCode.ERROR, stop_reason))
                raise
            finally:
                async with self._db.session() as session:
                    await session.execute(
                        update(RunStageRow)
                        .where(RunStageRow.id == stage_id)
                        .values(status=status, ended_at=func.now(), stop_reason=stop_reason)
                    )
                    await session.commit()
                await self._emit(
                    "run.stage_finished",
                    run_id,
                    {"stage": name, "status": status, "stop_reason": stop_reason},
                    trace_id,
                )

    async def finish_run(
        self, run_id: UUID, status: RunOutcome, stop_reason: str | None = None
    ) -> None:
        """End a running run: set its status and end time, total its LLM spend, emit
        `run.finished`. Raises `RunNotActiveError` if it is unknown or already ended.
        """
        spend = (
            select(func.coalesce(func.sum(LlmCallRow.usd), 0))
            .where(LlmCallRow.run_id == run_id)
            .scalar_subquery()
        )
        stmt = (
            update(RunRow)
            .where(RunRow.id == run_id, RunRow.status == "running")
            .values(status=status, ended_at=func.now(), total_usd=spend)
            .returning(RunRow.total_usd)
        )
        async with self._db.session() as session:
            total = (await session.execute(stmt)).scalar_one_or_none()
            if total is None:
                raise RunNotActiveError(str(run_id))
            await session.commit()
        await self._emit(
            "run.finished",
            run_id,
            {"status": status, "total_usd": str(total), "stop_reason": stop_reason},
        )

    async def _emit(
        self, event_type: str, run_id: UUID, payload: dict[str, object], trace_id: str | None = None
    ) -> None:
        event = Event(type=event_type, source=SOURCE, run_id=run_id, payload=payload)
        if trace_id is not None:
            event = event.model_copy(update={"trace_id": trace_id})
        await self._bus.publish(event)
