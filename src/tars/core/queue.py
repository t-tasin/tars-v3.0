"""Redis-backed job queue over a PostgreSQL record.

PostgreSQL is the only source of truth. A Redis list entry is nothing but a job id, a
wake-up signal: the worker claims the persisted row and runs the spec stored in it, never
anything read from Redis. `enqueue` writes the `jobs` row first and then pushes the id, so
a flushed or restarted Redis loses only list entries, and `Worker.requeue_from_db` rebuilds
them from the rows.

Delivery is at least once, with a bound. A claim records when it happened and how many
times; `requeue_from_db` returns jobs stuck in `dispatched` past a visibility timeout to
the queue, and marks a job abandoned once it has used up its attempts. Executors must
therefore be safe to run twice for the same job.

Popping uses a blocking pop with a short finite timeout: `timeout=0` blocks server-side
forever and is killed first by any client socket timeout.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

from pydantic import ValidationError
from redis.asyncio import Redis
from sqlalchemy import func, select, update

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.jobspec import Executor, JobResult, JobSpec
from tars.core.logging import get_logger
from tars.core.models import JobRow
from tars.core.redaction import redact_json_text

log = get_logger(__name__)

QUEUE_KEY = "tars:jobs:queue"
ABANDONED = "abandoned"


async def enqueue(redis: Redis, db: Database, job: JobSpec, *, queue_key: str = QUEUE_KEY) -> None:
    """Write the job's row as `queued`, then push its id onto the Redis list."""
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
    await redis.rpush(queue_key, str(job.id))


def _as_job_id(raw: bytes | str) -> UUID | None:
    """A list entry as a job id; None if it is not valid text or not a UUID.

    Handles both `bytes` and `str`, so it does not depend on the client's `decode_responses`.
    """
    try:
        return UUID(raw.decode() if isinstance(raw, bytes) else raw)
    except ValueError:  # includes undecodable bytes
        return None


def _job_event(
    event_type: str, job_id: UUID, run_id: UUID | None, result: JobResult | None, status: str
) -> Event:
    """A job event. Payloads carry ids, status and an error type; never output or text."""
    payload: dict[str, object] = {"job_id": str(job_id), "status": status}
    if result is not None:
        payload["tokens_used"] = result.tokens_used
        payload["actual_usd"] = None if result.actual_usd is None else str(result.actual_usd)
        payload["artifacts_path"] = result.artifacts_path
        payload["error_type"] = result.error_type
    return Event(type=event_type, source="worker", run_id=run_id, payload=payload)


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
        visibility_timeout: timedelta = timedelta(minutes=15),
        max_attempts: int = 3,
        reap_interval: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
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
        self._visibility_timeout = visibility_timeout
        self._max_attempts = max_attempts
        self._reap_interval = reap_interval
        self._clock = clock

    async def requeue_from_db(self, db: Database) -> int:
        """Rebuild the Redis list from the database; return how many `queued` rows exist.

        First, jobs stuck in `dispatched` past the visibility timeout (a live worker keeps
        renewing its lease, so these have lost their worker) are handled: those with
        attempts left go back to `queued`, the rest are marked failed as abandoned, with a
        `job.failed` event. Then the id of every `queued` row that is not already in the
        list is pushed. List entries that are not job ids are ignored.
        """
        cutoff = datetime.now(UTC) - self._visibility_timeout
        stuck = (JobRow.status == "dispatched", JobRow.claimed_at < cutoff)
        async with db.session() as session:
            abandoned = (
                await session.execute(
                    update(JobRow)
                    .where(*stuck, JobRow.attempts >= self._max_attempts)
                    .values(
                        status="failed",
                        result={"error_type": ABANDONED},
                        updated_at=func.now(),
                    )
                    .returning(JobRow.id, JobRow.run_id)
                )
            ).all()
            await session.execute(
                update(JobRow)
                .where(*stuck, JobRow.attempts < self._max_attempts)
                .values(status="queued", updated_at=func.now())
            )
            queued = (
                (
                    await session.execute(
                        select(JobRow.id)
                        .where(JobRow.status == "queued")
                        .order_by(JobRow.created_at)
                    )
                )
                .scalars()
                .all()
            )
            await session.commit()

        for job_id, run_id in abandoned:
            log.warning("job.abandoned", job_id=str(job_id))
            result = JobResult(job_id=job_id, status="failed", output="", error_type=ABANDONED)
            await self._bus.publish(_job_event("job.failed", job_id, run_id, result, "failed"))
        present = await self._ids_in_list()
        for job_id in queued:
            if job_id not in present:
                await self._redis.rpush(self._queue_key, str(job_id))
        return len(queued)

    async def _ids_in_list(self) -> set[UUID]:
        try:
            entries = await self._redis.lrange(self._queue_key, 0, -1)
        except UnicodeDecodeError:  # a client that decodes responses met a non-text entry
            return set()  # treat as nothing present: a duplicate push is harmless
        return {job_id for raw in entries if (job_id := _as_job_id(raw)) is not None}

    async def _pop(self, timeout: float) -> UUID | None:  # noqa: ASYNC109 - the redis pop's own timeout
        popped = await self._redis.blpop([self._queue_key], timeout=timeout)
        if popped is None:
            return None
        _, raw = popped
        job_id = _as_job_id(raw)
        if job_id is None:
            log.warning("job.entry_discarded", reason="not_a_job_id")
        return job_id

    async def _claim(self, job_id: UUID) -> tuple[dict, int, UUID | None] | None:
        """Move the row from `queued` to `dispatched`; return its stored spec, the attempt
        number this claim took, and its run id.

        The row, not the list, decides which worker runs a job and how often: a list entry
        can be duplicated, forged or stale. None means there was nothing claimable.
        """
        stmt = (
            update(JobRow)
            .where(JobRow.id == job_id, JobRow.status == "queued")
            .values(
                status="dispatched",
                claimed_at=func.now(),
                attempts=JobRow.attempts + 1,
                updated_at=func.now(),
            )
            .returning(JobRow.spec, JobRow.attempts, JobRow.run_id)
        )
        async with self._db.session() as session:
            claimed = (await session.execute(stmt)).one_or_none()
            await session.commit()
        return None if claimed is None else (claimed[0], claimed[1], claimed[2])

    async def _persist_result(self, job_id: UUID, result: JobResult, attempts: int) -> bool:
        """Record the result if, and only if, the row is still held by the claim that
        produced it (`dispatched`, with the same attempt number). False means the claim was
        superseded or the job already reached a terminal state; the row is left alone.
        """
        stored: dict[str, object] = {
            "tokens_used": result.tokens_used,
            "artifacts_path": result.artifacts_path,
        }
        if result.status == "succeeded":
            stored["output"] = redact_json_text(result.output)
        else:
            stored["error_type"] = result.error_type
        stmt = (
            update(JobRow)
            .where(
                JobRow.id == job_id,
                JobRow.status == "dispatched",
                JobRow.attempts == attempts,
            )
            .values(
                status=result.status,
                actual_usd=result.actual_usd,
                result=stored,
                updated_at=func.now(),
            )
            .returning(JobRow.id)
        )
        async with self._db.session() as session:
            written = (await session.execute(stmt)).scalar_one_or_none()
            await session.commit()
        return written is not None

    async def _renew_once(self, job_id: UUID, attempts: int) -> None:
        stmt = (
            update(JobRow)
            .where(
                JobRow.id == job_id,
                JobRow.status == "dispatched",
                JobRow.attempts == attempts,
            )
            .values(claimed_at=func.now())
        )
        async with self._db.session() as session:
            await session.execute(stmt)
            await session.commit()

    async def _renew_lease(self, job_id: UUID, attempts: int) -> None:
        """Keep the claim fresh while the executor runs, so the reaper only reclaims jobs
        whose worker has stopped. A failed renewal is logged and the job carries on.
        """
        interval = self._visibility_timeout.total_seconds() / 3
        while True:
            await asyncio.sleep(interval)
            try:
                await self._renew_once(job_id, attempts)
            except Exception as exc:
                log.warning(
                    "job.lease_renewal_failed", job_id=str(job_id), error_type=describe_error(exc)
                )

    async def _finish(self, job_id: UUID, attempts: int, result: JobResult, run_id: UUID | None):
        """Persist a result under the claim's fence; True if it was recorded and published."""
        try:
            recorded = await self._persist_result(job_id, result, attempts)
        except Exception as exc:
            # The row stays `dispatched`; the reaper re-queues it after the visibility timeout.
            log.warning("job.persist_failed", job_id=str(job_id), error_type=describe_error(exc))
            return False
        if not recorded:
            log.warning("job.result_discarded", job_id=str(job_id), reason="claim_superseded")
            return False
        await self._bus.publish(
            _job_event(
                "job.completed" if result.status == "succeeded" else "job.failed",
                job_id,
                run_id,
                result,
                result.status,
            )
        )
        return True

    async def _process(self, job_id: UUID) -> JobResult | None:
        claimed = await self._claim(job_id)
        if claimed is None:
            log.warning("job.entry_discarded", job_id=str(job_id), reason="not_claimable")
            return None
        stored, attempts, run_id = claimed
        try:
            job = JobSpec.model_validate(stored)
        except ValidationError as exc:
            log.warning("job.spec_invalid", job_id=str(job_id), error_type=describe_error(exc))
            result = JobResult(
                job_id=job_id, status="failed", output="", error_type=describe_error(exc)
            )
            await self._finish(job_id, attempts, result, run_id)
            return result

        try:
            await self._bus.publish(
                Event(
                    type="job.dispatched",
                    source="worker",
                    run_id=job.run_id,
                    payload={"job_id": str(job_id), "purpose": job.purpose},
                )
            )
        except Exception as exc:  # the event is informational: the job still runs
            log.warning(
                "job.dispatch_event_failed", job_id=str(job_id), error_type=describe_error(exc)
            )

        lease = asyncio.create_task(self._renew_lease(job_id, attempts), name=f"lease-{job_id}")
        try:
            result = await self._executor.execute_job(job)
        except Exception as exc:  # an executor failure becomes a failed job, not a dead worker
            log.warning("job.executor_error", job_id=str(job_id), error_type=describe_error(exc))
            result = JobResult(
                job_id=job_id, status="failed", output="", error_type=describe_error(exc)
            )
        finally:
            lease.cancel()
            await asyncio.gather(lease, return_exceptions=True)

        if result.job_id != job_id:
            # Every write and event belongs to the claimed job, whatever the executor returned.
            log.warning("job.result_job_mismatch", job_id=str(job_id))
            result = JobResult(
                job_id=job_id, status="failed", output="", error_type="result_job_mismatch"
            )

        if not await self._finish(job_id, attempts, result, run_id):
            return result

        if self._on_result is not None:
            try:
                await self._on_result(job, result)
            except Exception as exc:
                log.warning(
                    "worker.on_result_failed", job_id=str(job_id), error_type=describe_error(exc)
                )

        return result

    async def run_once(self, timeout: float = 5.0) -> JobResult | None:  # noqa: ASYNC109 - see _pop
        """Pop and process one queued job. Returns None if nothing arrived within `timeout`
        seconds, or if the popped entry was discarded (not a job id, or no claimable row).
        """
        job_id = await self._pop(timeout)
        if job_id is None:
            return None
        return await self._process(job_id)

    async def run_forever(self) -> None:
        """Resident worker loop. Only cancellation ends it.

        The loop reaps for itself: it calls `requeue_from_db` once at start and then every
        `reap_interval` seconds, between pops, so a job whose list entry was lost (Redis
        flushed, or a claim that failed) or that is stuck in `dispatched` comes back
        without any outside caller. Any other error (Redis or database trouble, a failed
        reap, a malformed entry) is logged by type, backed off, and survived.
        """
        next_reap = self._clock()
        pop_timeout = min(2.0, max(self._reap_interval, 0.05))
        while True:
            try:
                if self._clock() >= next_reap:
                    next_reap = self._clock() + self._reap_interval
                    await self._reap()
                await self.run_once(timeout=pop_timeout)
            except Exception as exc:
                log.warning("worker.loop_error", error_type=describe_error(exc))
                await asyncio.sleep(self._retry_delay_s)

    async def _reap(self) -> None:
        try:
            await self.requeue_from_db(self._db)
        except Exception as exc:
            log.warning("worker.reap_failed", error_type=describe_error(exc))
