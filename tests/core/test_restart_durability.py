from datetime import timedelta
from decimal import Decimal

from redis.asyncio import Redis

from tars.core.approvals import ApprovalEngine
from tars.core.bus import EventBus
from tars.core.events_query import events_after
from tars.core.jobspec import JobResult, JobSpec
from tars.core.models import RunRow
from tars.core.queue import QUEUE_KEY, Worker, enqueue
from tars.core.runs import RunRecorder
from tests.core.fakes import FakeExecutor


async def test_flush_redis_mid_run_loses_nothing(redis: Redis, db_as):  # CORE-03
    pipeline, gateway = db_as("tars_pipeline"), db_as("tars_gateway")
    recorder = RunRecorder(pipeline, EventBus(redis, pipeline))
    approvals = ApprovalEngine(pipeline, EventBus(redis, pipeline))
    run = await recorder.start_run("demo", "test")
    approval = await approvals.request("demo.act", "L1", "x", timedelta(hours=1), "test", run)
    job = JobSpec(purpose="demo", prompt="p", run_id=run, reserved_usd=Decimal("0.5"))
    await enqueue(redis, gateway, job)

    await redis.flushall()  # Redis restarts with nothing in it
    assert await redis.llen(QUEUE_KEY) == 0

    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker2 = Worker(redis, EventBus(redis, gateway), executor, gateway)
    assert await worker2.requeue_from_db(gateway) == 1
    result = await worker2.run_once(timeout=1.0)

    assert result is not None and result.job_id == job.id
    assert (await approvals.get(approval.id)).status == "pending"
    async with pipeline.session() as session:
        assert (await session.get(RunRow, run)).status == "running"
    types = [e.type for _, e in await events_after(pipeline, after_seq=None, run_id=run)]
    assert types[:2] == ["run.started", "approval.requested"]
    assert "job.completed" in types
