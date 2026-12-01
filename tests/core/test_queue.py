import asyncio
from datetime import timedelta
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
from tests.db.helpers import execute
from tests.waiting import stop, wait_until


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


async def test_enqueue_writes_the_job_row_then_pushes_only_its_id(redis, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi", reserved_usd=Decimal("0.123456"))

    await enqueue(redis, gateway, job)

    row = await _row(gateway, job.id)
    assert row.status == "queued"
    assert row.purpose == "test.unit"
    assert row.reserved_usd == Decimal("0.123456")
    assert await redis.lrange(QUEUE_KEY, 0, -1) == [str(job.id).encode()]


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
    canned = JobResult(job_id=job.id, status="failed", output="", error_type="Boom")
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
    assert result.error_type == "RuntimeError"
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
    await redis.rpush(QUEUE_KEY, str(job.id))
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    assert await worker.run_once(timeout=1.0) is not None
    assert await worker.run_once(timeout=1.0) is None

    assert len(executor.calls) == 1


async def test_a_popped_entry_with_no_job_row_is_not_executed(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await redis.rpush(QUEUE_KEY, str(job.id))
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

    pushed = {UUID(raw.decode()) for raw in await redis.lrange(QUEUE_KEY, 0, -1)}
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


# -- Redis is a wake-up signal: the persisted row is the only authority ----------------------


async def test_a_forged_entry_with_a_queued_id_runs_the_persisted_content(
    redis, worker_bus, gateway
):
    job = JobSpec(
        purpose="real.purpose", prompt="real prompt", run_id=uuid4(), budget_line="agents"
    )
    await enqueue(redis, gateway, job)
    forged = job.model_copy(update={"prompt": "forged", "purpose": "forged", "run_id": uuid4()})
    await redis.lpush(QUEUE_KEY, forged.model_dump_json())
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    seen: list[JobSpec] = []

    async def finisher(spec: JobSpec, result: JobResult) -> None:
        seen.append(spec)

    worker = make_worker(redis, worker_bus, gateway, executor, on_result=finisher)

    assert await worker.run_once(timeout=1.0) is None  # the forged entry is discarded
    assert await worker.run_once(timeout=1.0) is not None

    assert executor.calls == [job] == seen


async def test_an_entry_that_is_not_a_uuid_is_discarded_and_the_next_job_runs(
    redis, worker_bus, gateway, log_entries
):
    await redis.rpush(QUEUE_KEY, "not-a-uuid\xff")
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    worker = make_worker(
        redis,
        worker_bus,
        gateway,
        FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok")),
    )

    assert await worker.run_once(timeout=1.0) is None
    result = await worker.run_once(timeout=1.0)

    assert result is not None and result.job_id == job.id
    assert any(e["event"] == "job.entry_discarded" for e in log_entries)


async def test_an_unknown_id_is_discarded_and_the_next_job_runs(redis, worker_bus, gateway):
    await redis.rpush(QUEUE_KEY, str(uuid4()))
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    assert await worker.run_once(timeout=1.0) is None
    assert (await worker.run_once(timeout=1.0)).job_id == job.id
    assert len(executor.calls) == 1


# -- Failures keep the error class only -------------------------------------------------------

MARKER = "sk-test-MARKER"


async def test_failure_text_reaches_no_row_event_or_log(redis, worker_bus, gateway, log_entries):
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=uuid4())
    await enqueue(redis, gateway, job)

    def explode(_job: JobSpec) -> JobResult:
        raise RuntimeError(MARKER)

    async def finisher(spec: JobSpec, result: JobResult) -> None:
        raise ValueError(MARKER)

    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(explode), on_result=finisher)

    await worker.run_once(timeout=1.0)

    row = await _row(gateway, job.id)
    assert row.status == "failed" and row.result == {
        "error_type": "RuntimeError",
        "tokens_used": None,
        "artifacts_path": None,
    }
    events = await events_after(gateway, after_seq=None, run_id=job.run_id)
    assert [e.type for _, e in events] == ["job.dispatched", "job.failed"]
    assert events[-1][1].payload["error_type"] == "RuntimeError"
    assert MARKER not in str(row.result) + str([e.payload for _, e in events])
    assert MARKER not in str(log_entries)
    assert any(e.get("error_type") == "ValueError" for e in log_entries)


async def test_a_failed_result_keeps_no_output_and_events_never_carry_output(
    redis, worker_bus, gateway
):
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=uuid4())
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="failed", output=MARKER, error_type="Boom")
    await make_worker(redis, worker_bus, gateway, FakeExecutor(canned)).run_once(timeout=1.0)

    row = await _row(gateway, job.id)
    events = await events_after(gateway, after_seq=None, run_id=job.run_id)
    assert row.result["error_type"] == "Boom" and "output" not in row.result
    assert MARKER not in str([e.payload for _, e in events])


async def test_a_successful_job_stores_its_output_but_events_carry_none(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=uuid4())
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="succeeded", output="the answer")
    await make_worker(redis, worker_bus, gateway, FakeExecutor(canned)).run_once(timeout=1.0)

    row = await _row(gateway, job.id)
    events = await events_after(gateway, after_seq=None, run_id=job.run_id)
    assert row.result["output"] == "the answer"
    assert "the answer" not in str([e.payload for _, e in events])


# -- Delivery: at least once, bounded ---------------------------------------------------------


async def _age_claim(gateway, job_id: UUID, attempts: int) -> None:
    await execute(
        gateway,
        "UPDATE jobs SET status='dispatched', claimed_at=now() - interval '1 hour',"
        " attempts=:n WHERE id=:id",
        n=attempts,
        id=job_id,
    )


async def test_claim_records_the_time_and_the_attempt_count(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    canned = JobResult(job_id=job.id, status="succeeded", output="ok")
    await make_worker(redis, worker_bus, gateway, FakeExecutor(canned)).run_once(timeout=1.0)

    row = await _row(gateway, job.id)
    assert row.attempts == 1 and row.claimed_at is not None


async def test_a_job_left_dispatched_past_the_timeout_is_requeued_and_executed(
    redis, worker_bus, gateway
):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    await redis.flushall()
    await _age_claim(gateway, job.id, attempts=1)
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    assert await worker.requeue_from_db(gateway) == 1
    result = await worker.run_once(timeout=1.0)

    assert result is not None and result.job_id == job.id
    row = await _row(gateway, job.id)
    assert row.status == "succeeded" and row.attempts == 2


async def test_a_recently_claimed_job_is_not_requeued(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    await execute(
        gateway,
        "UPDATE jobs SET status='dispatched', claimed_at=now(), attempts=1 WHERE id=:id",
        id=job.id,
    )
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(lambda j: None))
    await redis.flushall()

    assert await worker.requeue_from_db(gateway) == 0
    assert (await _row(gateway, job.id)).status == "dispatched"


async def test_a_job_at_the_attempt_limit_is_abandoned_with_an_event(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=uuid4())
    await enqueue(redis, gateway, job)
    await redis.flushall()
    await _age_claim(gateway, job.id, attempts=3)
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    assert await worker.requeue_from_db(gateway) == 0

    row = await _row(gateway, job.id)
    assert row.status == "failed" and row.result["error_type"] == "abandoned"
    assert await redis.llen(QUEUE_KEY) == 0
    [(_, event)] = await events_after(gateway, after_seq=None, run_id=job.run_id)
    assert event.type == "job.failed"
    assert event.payload["error_type"] == "abandoned" and event.payload["job_id"] == str(job.id)


async def test_the_visibility_timeout_and_attempt_limit_are_configurable(
    redis, worker_bus, gateway
):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    await redis.flushall()
    await _age_claim(gateway, job.id, attempts=1)
    worker = make_worker(
        redis,
        worker_bus,
        gateway,
        FakeExecutor(lambda j: None),
        visibility_timeout=timedelta(hours=2),
        max_attempts=1,
    )

    assert await worker.requeue_from_db(gateway) == 0
    assert (await _row(gateway, job.id)).status == "dispatched"  # still inside the timeout


async def test_a_persist_failure_leaves_the_row_dispatched(redis, worker_bus, gateway, monkeypatch):
    job = JobSpec(purpose="test.unit", prompt="hi", run_id=uuid4())
    await enqueue(redis, gateway, job)
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor)

    async def broken(result: JobResult) -> None:
        raise OSError("database went away")

    monkeypatch.setattr(worker, "_persist_result", broken)

    await worker.run_once(timeout=1.0)  # must not raise

    assert len(executor.calls) == 1
    assert (await _row(gateway, job.id)).status == "dispatched"
    types = [e.type for _, e in await events_after(gateway, after_seq=None, run_id=job.run_id)]
    assert "job.completed" not in types


async def test_run_forever_survives_a_malformed_entry(redis, worker_bus, gateway):
    await redis.rpush(QUEUE_KEY, b"\xff\xfe not a job")
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor, retry_delay_s=0)
    task = asyncio.create_task(worker.run_forever())
    try:

        async def done() -> bool:
            return (await _row(gateway, job.id)).status == "succeeded"

        await wait_until(done)
    finally:
        await stop(task)


async def test_run_forever_survives_a_database_error_during_claim(
    redis, worker_bus, gateway, monkeypatch
):
    first = JobSpec(purpose="test.unit", prompt="first")
    second = JobSpec(purpose="test.unit", prompt="second")
    await enqueue(redis, gateway, first)
    await enqueue(redis, gateway, second)
    executor = FakeExecutor(lambda j: JobResult(job_id=j.id, status="succeeded", output="ok"))
    worker = make_worker(redis, worker_bus, gateway, executor, retry_delay_s=0)
    real_claim = worker._claim
    failures = 0

    async def flaky_claim(job_id: UUID):
        nonlocal failures
        if failures == 0:
            failures += 1
            raise OSError("database went away")
        return await real_claim(job_id)

    monkeypatch.setattr(worker, "_claim", flaky_claim)
    task = asyncio.create_task(worker.run_forever())
    try:

        async def second_done() -> bool:
            return (await _row(gateway, second.id)).status == "succeeded"

        await wait_until(second_done)
        # The first job's list entry was lost with the failed claim; its row is still queued
        # and the reaper brings it back.
        assert (await _row(gateway, first.id)).status == "queued"
        assert await worker.requeue_from_db(gateway) == 1

        async def first_done() -> bool:
            return (await _row(gateway, first.id)).status == "succeeded"

        await wait_until(first_done)
    finally:
        await stop(task)


# -- The worker loop reaps for itself ---------------------------------------------------------


def _ok(job: JobSpec) -> JobResult:
    return JobResult(job_id=job.id, status="succeeded", output="ok")


async def _succeeded(gateway, job_id: UUID) -> bool:
    return (await _row(gateway, job_id)).status == "succeeded"


async def test_run_forever_picks_up_a_queued_row_that_has_no_redis_entry(
    redis, worker_bus, gateway
):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    await redis.flushall()
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(_ok), reap_interval=0.05)
    task = asyncio.create_task(worker.run_forever())
    try:
        await wait_until(lambda: _succeeded(gateway, job.id))
    finally:
        await stop(task)


async def test_run_forever_picks_up_a_job_stuck_in_dispatched(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    await redis.flushall()
    await _age_claim(gateway, job.id, attempts=1)
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(_ok), reap_interval=0.05)
    task = asyncio.create_task(worker.run_forever())
    try:
        await wait_until(lambda: _succeeded(gateway, job.id))
    finally:
        await stop(task)


async def test_run_forever_keeps_reaping_while_it_runs(redis, worker_bus, gateway):
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(_ok), reap_interval=0.05)
    task = asyncio.create_task(worker.run_forever())
    try:
        await asyncio.sleep(0)  # let the loop start and finish its first reap
        job = JobSpec(purpose="test.unit", prompt="hi")
        await enqueue(redis, gateway, job)
        await redis.flushall()  # the entry is lost after the loop is already running
        await wait_until(lambda: _succeeded(gateway, job.id))
    finally:
        await stop(task)


async def test_a_reap_that_raises_does_not_stop_the_loop(
    redis, worker_bus, gateway, monkeypatch, log_entries
):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(_ok), reap_interval=0.02)
    real_reap = worker.requeue_from_db
    calls = 0

    async def flaky_reap(db):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise OSError(MARKER)
        return await real_reap(db)

    monkeypatch.setattr(worker, "requeue_from_db", flaky_reap)
    task = asyncio.create_task(worker.run_forever())
    try:
        await wait_until(lambda: calls >= 3)
        await wait_until(lambda: _succeeded(gateway, job.id))
    finally:
        await stop(task)
    assert any(e["event"] == "worker.reap_failed" for e in log_entries)
    assert MARKER not in str(log_entries)


async def test_pushing_an_id_that_is_already_in_the_list_is_harmless(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)  # the id is already in the Redis list
    executor = FakeExecutor(_ok)
    worker = make_worker(redis, worker_bus, gateway, executor)

    await worker.requeue_from_db(gateway)
    await redis.rpush(QUEUE_KEY, str(job.id))
    first = await worker.run_once(timeout=1.0)
    while await redis.llen(QUEUE_KEY):  # drain every duplicate entry
        assert await worker.run_once(timeout=1.0) is None

    assert first is not None and len(executor.calls) == 1
    row = await _row(gateway, job.id)
    assert row.status == "succeeded" and row.attempts == 1


async def test_requeue_does_not_grow_the_list_with_ids_it_already_holds(redis, worker_bus, gateway):
    job = JobSpec(purpose="test.unit", prompt="hi")
    await enqueue(redis, gateway, job)
    worker = make_worker(redis, worker_bus, gateway, FakeExecutor(_ok))

    await worker.requeue_from_db(gateway)
    await worker.requeue_from_db(gateway)

    assert await redis.lrange(QUEUE_KEY, 0, -1) == [str(job.id).encode()]
