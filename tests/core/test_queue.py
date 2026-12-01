import asyncio
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from redis.exceptions import TimeoutError as RedisTimeoutError
from sqlalchemy.exc import DBAPIError

from tars.core.bus import EventBus
from tars.core.events_query import events_after
from tars.core.jobspec import JobResult, JobSpec
from tars.core.models import JobRow
from tars.core.queue import QUEUE_KEY, Worker, enqueue
from tests.core.fakes import FakeExecutor


@pytest.fixture
def gateway(db_as):
    """The queue runs in the gateway process: the role that owns the jobs table."""
    return db_as("tars_gateway")


@pytest.fixture
def worker_bus(redis, gateway):
    return EventBus(redis, gateway)


def make_worker(redis, bus, gateway, executor, **kwargs) -> Worker:
    return Worker(redis, bus, executor, gateway, **kwargs)


async def _row(gateway, job_id: UUID) -> JobRow:
    async with gateway.session() as session:
        row = await session.get(JobRow, job_id)
    assert row is not None
    return row


async def test_enqueue_writes_the_job_row_then_pushes_the_spec(redis, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi", reserved_usd=Decimal("0.123456"))

    await enqueue(redis, gateway, job)

    row = await _row(gateway, job.id)
    assert row.status == "queued"
    assert row.purpose == "test.unit"
    assert row.reserved_usd == Decimal("0.123456")
    raw = await redis.lpop(QUEUE_KEY)
    assert raw is not None
    assert JobSpec.model_validate_json(raw) == job


async def test_enqueue_stores_run_id_and_budget_line(redis, gateway):
    run = uuid4()
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=run, budget_line="agents")

    await enqueue(redis, gateway, job)

    row = await _row(gateway, job.id)
    assert row.run_id == run
    assert row.budget_line == "agents"


async def test_enqueue_does_not_push_when_the_row_cannot_be_written(redis, db):
    # The pipeline role has no write access to jobs, so persisting fails first.
    with pytest.raises(DBAPIError):
        await enqueue(redis, db, JobSpec(purpose="test.unit", prompt="hi"))

    assert await redis.llen(QUEUE_KEY) == 0


async def test_run_once_returns_none_when_queue_empty(redis, worker_bus, gateway):
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(lambda j: None))

    assert await worker.run_once(timeout=0.1) is None


async def test_run_once_processes_one_job_succeeded(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=uuid4())
    await enqueue(redis, gateway, job)
    canned = JobResult(
        job_id=job.id,
        status="succeeded",
        output="done",
        tokens_used=42,
        actual_usd=Decimal("0.010000"),
        artifacts_path="jobs/whatever",
    )
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(canned))

    result = await worker.run_once(timeout=1.0)

    assert result is canned
    row = await _row(gateway, job.id)
    assert row.status == "succeeded"
    assert row.actual_usd == Decimal("0.010000")
    assert row.result["tokens_used"] == 42
    assert row.result["artifacts_path"] == "jobs/whatever"
    assert row.spec["purpose"] == "test.unit"
    events = await events_after(gateway, after_seq=None, run_id=job.run_id)
    assert [e.type for _, e in events] == ["job.dispatched", "job.completed"]


async def test_run_once_processes_one_job_failed(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="failed", output="", error="boom")
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(canned))

    result = await worker.run_once(timeout=1.0)

    assert result.status == "failed"
    assert (await _row(gateway, job.id)).status == "failed"
    types = [e.type for _, e in await events_after(gateway, after_seq=None)]
    assert types == ["job.dispatched", "job.failed"]


async def test_run_once_marks_job_failed_when_executor_raises(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)

    def factory(_job: JobSpec) -> JobResult:
        raise RuntimeError("executor exploded")

    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(factory))

    result = await worker.run_once(timeout=1.0)

    assert result.status == "failed"
    assert "executor exploded" in result.error
    assert (await _row(gateway, job.id)).status == "failed"


async def test_run_once_only_consumes_one_job(redis, worker_bus, gateway):
    job_a = JobSpec(purpose="test.unit", prompt="a")
    job_b = JobSpec(purpose="test.unit", prompt="b")
    await enqueue(redis, gateway, job_a)
    await enqueue(redis, gateway, job_b)
    executor = FakeExecutor(
        lambda job: JobResult(job_id=job.id, status="succeeded", output=job.prompt)
    )
    worker = make_worker(redis, worker_bus, gateway, executor)

    first = await worker.run_once(timeout=1.0)
    assert first.job_id == job_a.id
    assert await redis.llen(QUEUE_KEY) == 1

    second = await worker.run_once(timeout=1.0)
    assert second.job_id == job_b.id


async def test_a_job_entry_pushed_twice_is_processed_once(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    await redis.rpush(QUEUE_KEY, job.model_dump_json())
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    assert await worker.run_once(timeout=1.0) is not None
    assert await worker.run_once(timeout=1.0) is None

    assert len(executor.calls) == 1


async def test_a_popped_entry_with_no_job_row_is_not_executed(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await redis.rpush(QUEUE_KEY, job.model_dump_json())
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    assert await worker.run_once(timeout=1.0) is None

    assert executor.calls == []


async def test_requeue_from_db_pushes_every_queued_row_and_only_those(redis, worker_bus, gateway):
    queued = [JobSpec(purpose="test.unit", prompt=str(i)) for i in range(2)]
    done = JobSpec(purpose="test.unit", prompt="done")
    for job in (*queued, done):
        await enqueue(redis, gateway, job)
    await redis.flushall()
    worker = make_worker(
        redis,
        worker_bus,
        gateway,
        FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok")),
    )
    async with gateway.session() as session:
        row = await session.get(JobRow, done.id)
        row.status = "succeeded"
        await session.commit()

    assert await worker.requeue_from_db(gateway) == 2

    pushed = {JobSpec.model_validate_json(raw).id for raw in await redis.lrange(QUEUE_KEY, 0, -1)}
    assert pushed == {j.id for j in queued}


async def test_on_result_hook_called_with_spec_and_result(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="succeeded", output="done")
    seen: list[tuple[JobSpec, JobResult]] = []

    async def finisher(spec: JobSpec, result: JobResult) -> None:
        seen.append((spec, result))

    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(canned), on_result=finisher)
    await worker.run_once(timeout=1.0)

    assert len(seen) == 1
    assert seen[0][0].id == job.id
    assert seen[0][1] is canned


async def test_on_result_hook_failure_does_not_kill_worker(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="succeeded", output="done")

    async def boom(spec: JobSpec, result: JobResult) -> None:
        raise RuntimeError("finisher exploded")

    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(canned), on_result=boom)

    assert await worker.run_once(timeout=1.0) is canned  # must not raise


async def test_run_forever_survives_transient_redis_timeouts(
    redis, worker_bus, gateway, monkeypatch
):
    """A blocking pop that outlives the client's socket timeout raises a redis TimeoutError;
    the loop must back off, retry, and keep processing."""
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="succeeded", output="done")
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(canned), retry_delay_s=0)
    calls = 0
    real_run_once = worker.run_once

    async def flaky(timeout: float = 5.0):  # noqa: ASYNC109 - mimics run_once's signature
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RedisTimeoutError("Timeout reading from socket")
        result = await real_run_once(timeout=0.1)
        if result is not None:
            raise asyncio.CancelledError  # the job was processed: end the loop
        return result

    monkeypatch.setattr(worker, "run_once", flaky)

    with pytest.raises(asyncio.CancelledError):
        await worker.run_forever()

    assert calls >= 2
    assert (await _row(gateway, job.id)).status == "succeeded"
