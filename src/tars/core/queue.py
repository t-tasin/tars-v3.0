"""Redis-backed job queue over a PostgreSQL record.

`enqueue` writes the `jobs` row first and then pushes the spec onto a Redis list, so the
database always knows every job. A flushed or restarted Redis loses only the list entries,
and `Worker.requeue_from_db` rebuilds them from the rows still marked `queued`.

`Worker` pops jobs, claims each row, dispatches it to an injected `Executor`, and mirrors
the outcome onto the row and the event bus. Popping uses a blocking pop with a short finite
timeout: `timeout=0` blocks server-side forever and is killed first by any client socket
timeout.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from decimal import Decimal

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from sqlalchemy import func, select, update

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.events import Event
from tars.core.jobspec import Executor, JobResult, JobSpec
from tars.core.logging import get_logger
from tars.core.models import JobRow

log = get_logger(__name__)

QUEUE_KEY = "tars:jobs:queue"


async def enqueue(redis: Redis, db: Database, job: JobSpec, *, queue_key: str = QUEUE_KEY) -> None:
    """Write the job's row as `queued`, then push its spec onto the Redis list."""
    async with db.session() as session:
        session.add(
            JobRow(
                id=job.id,
                purpose=job.purpose,
                spec=job.model_dump(mode="json"),
                status="queued",
                reserved_usd=job.reserved_usd or Decimal(0),
                run_id=job.run_id,
                budget_line=job.budget_line,
            )
        )
        await session.commit()
    await redis.rpush(queue_key, job.model_dump_json())


class Worker:
    def __init__(
        self,
        redis: Redis,
        bus: EventBus,
        executor: Executor,
        db: Database,
        queue_key: str = QUEUE_KEY,
        on_result: Callable[[JobSpec, JobResult], Awaitable[None]] | None = None,
        retry_delay_s: float = 2.0,
    ) -> None:
        self._redis = redis
        self._bus = bus
        self._executor = executor
        self._db = db
        self._queue_key = queue_key
        # Optional finisher run after the terminal event and result are persisted. A
        # finisher crash is isolated to a log line, never a dead worker loop.
        self._on_result = on_result
        self._retry_delay_s = retry_delay_s

    async def requeue_from_db(self, db: Database) -> int:
        """Push every `queued` job row back onto the Redis list; return how many."""
        async with db.session() as session:
            rows = (
                (
                    await session.execute(
                        select(JobRow.spec)
                        .where(JobRow.status == "queued")
                        .order_by(JobRow.created_at)
                    )
                )
                .scalars()
                .all()
            )
        for spec in rows:
            await self._redis.rpush(self._queue_key, JobSpec.model_validate(spec).model_dump_json())
        return len(rows)

    async def _pop(self, timeout: float) -> JobSpec | None:  # noqa: ASYNC109 - the redis pop's own timeout
        popped = await self._redis.blpop([self._queue_key], timeout=timeout)
        if popped is None:
            return None
        _, raw = popped
        return JobSpec.model_validate_json(raw)

    async def _claim(self, job: JobSpec) -> bool:
        """Move the row from `queued` to `dispatched`; False if it was not claimable.

        A list entry can be duplicated (a requeue while Redis still holds the job), so the
        row, not the list, decides which worker runs a job, and only once.
        """
        stmt = (
            update(JobRow)
            .where(JobRow.id == job.id, JobRow.status == "queued")
            .values(status="dispatched", updated_at=func.now())
            .returning(JobRow.id)
        )
        async with self._db.session() as session:
            claimed = (await session.execute(stmt)).scalar_one_or_none()
            await session.commit()
        return claimed is not None

    async def _persist_result(self, result: JobResult) -> None:
        stmt = (
            update(JobRow)
            .where(JobRow.id == result.job_id)
            .values(
                status=result.status,
                actual_usd=result.actual_usd,
                result=result.model_dump(mode="json", exclude={"job_id", "status", "actual_usd"}),
                updated_at=func.now(),
            )
        )
        async with self._db.session() as session:
            await session.execute(stmt)
            await session.commit()

    async def _process(self, job: JobSpec) -> JobResult | None:
        if not await self._claim(job):
            log.warning("job.not_claimable", job_id=str(job.id))
            return None
        await self._bus.publish(
            Event(
                type="job.dispatched",
                source="worker",
                run_id=job.run_id,
                payload={"job_id": str(job.id), "purpose": job.purpose},
            )
        )

        try:
            result = await self._executor.execute_job(job)
        except Exception as exc:  # an executor failure becomes a failed job, not a dead worker
            log.exception("job.executor_error", job_id=str(job.id))
            result = JobResult(job_id=job.id, status="failed", output="", error=str(exc))

        await self._persist_result(result)
        await self._bus.publish(
            Event(
                type="job.completed" if result.status == "succeeded" else "job.failed",
                source="worker",
                run_id=job.run_id,
                payload={
                    "job_id": str(result.job_id),
                    "status": result.status,
                    "tokens_used": result.tokens_used,
                    "actual_usd": None if result.actual_usd is None else str(result.actual_usd),
                    "artifacts_path": result.artifacts_path,
                    "error": result.error,
                    "output_preview": result.output[:500],
                },
            )
        )

        if self._on_result is not None:
            try:
                await self._on_result(job, result)
            except Exception:
                log.exception("worker.on_result_failed", job_id=str(job.id))

        return result

    async def run_once(self, timeout: float = 5.0) -> JobResult | None:  # noqa: ASYNC109 - see _pop
        """Pop and process one queued job. Returns None if nothing arrived within `timeout`
        seconds, or if the popped entry had no claimable job row (it is then not executed).
        """
        job = await self._pop(timeout)
        if job is None:
            return None
        return await self._process(job)

    async def run_forever(self) -> None:
        """Resident worker loop. Transient Redis errors back off and retry."""
        while True:
            try:
                await self.run_once(timeout=2.0)
            except (RedisConnectionError, RedisTimeoutError, TimeoutError) as exc:
                log.warning("worker.redis_retry", error=type(exc).__name__)
                await asyncio.sleep(self._retry_delay_s)
