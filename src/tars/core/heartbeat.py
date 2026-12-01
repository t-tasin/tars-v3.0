"""Executor heartbeat: a trivial ping that proves the executor can still run.

The ping goes straight to the injected executor, not through the queue, so it runs without
any queue infrastructure. A failed ping publishes `system.heartbeat_failed`, carrying the
status and an error type only, never executor output or message text.
"""

from __future__ import annotations

from tars.core.bus import EventBus
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.jobspec import Executor, JobSpec
from tars.core.logging import get_logger

log = get_logger(__name__)


async def _failed(bus: EventBus, job: JobSpec, status: str, error_type: str | None) -> None:
    log.warning("heartbeat.failed", job_id=str(job.id), status=status, error_type=error_type)
    await bus.publish(
        Event(
            type="system.heartbeat_failed",
            source="heartbeat",
            payload={"job_id": str(job.id), "status": status, "error_type": error_type},
        )
    )


async def run_heartbeat(executor: Executor, bus: EventBus) -> None:
    job = JobSpec(
        purpose="heartbeat.ping",
        prompt="Reply with exactly the word OK and nothing else.",
    )
    try:
        result = await executor.execute_job(job)
    except Exception as exc:  # an executor that cannot run is exactly what this detects
        await _failed(bus, job, "failed", describe_error(exc))
        return

    if result.status != "succeeded" or "OK" not in result.output:
        await _failed(bus, job, result.status, result.error_type)
        return

    log.info("heartbeat.ok", job_id=str(job.id))
    await bus.publish(
        Event(type="system.heartbeat_ok", source="heartbeat", payload={"job_id": str(job.id)})
    )
