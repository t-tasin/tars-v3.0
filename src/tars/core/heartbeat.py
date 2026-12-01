"""Executor heartbeat: a trivial ping that proves the executor can still run.

The ping goes straight to the injected executor, not through the queue, so it runs without
any queue infrastructure. A failed ping publishes `system.heartbeat_failed`.
"""

from __future__ import annotations

from tars.core.bus import EventBus
from tars.core.events import Event
from tars.core.jobspec import Executor, JobSpec
from tars.core.logging import get_logger

log = get_logger(__name__)


async def run_heartbeat(executor: Executor, bus: EventBus) -> None:
    job = JobSpec(
        purpose="heartbeat.ping",
        prompt="Reply with exactly the word OK and nothing else.",
    )
    try:
        result = await executor.execute_job(job)
    except Exception as exc:  # an executor that cannot run is exactly what this detects
        log.warning("heartbeat.failed", job_id=str(job.id), error=type(exc).__name__)
        await bus.publish(
            Event(
                type="system.heartbeat_failed",
                source="heartbeat",
                payload={"job_id": str(job.id), "status": "failed", "error": type(exc).__name__},
            )
        )
        return

    if result.status != "succeeded" or "OK" not in result.output:
        log.warning("heartbeat.failed", job_id=str(job.id), status=result.status)
        await bus.publish(
            Event(
                type="system.heartbeat_failed",
                source="heartbeat",
                payload={
                    "job_id": str(job.id),
                    "status": result.status,
                    "error": result.error,
                    "output": result.output,
                },
            )
        )
        return

    log.info("heartbeat.ok", job_id=str(job.id))
    await bus.publish(
        Event(type="system.heartbeat_ok", source="heartbeat", payload={"job_id": str(job.id)})
    )
