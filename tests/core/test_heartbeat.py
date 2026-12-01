from tars.core.events_query import events_after
from tars.core.heartbeat import run_heartbeat
from tars.core.jobspec import JobResult, JobSpec
from tests.core.fakes import FakeExecutor


def _result(job: JobSpec, **kwargs) -> JobResult:
    return JobResult(job_id=job.id, **kwargs)


async def _types(db) -> list[str]:
    return [e.type for _, e in await events_after(db, after_seq=None)]


async def test_run_heartbeat_publishes_ok_on_success(db, bus):
    executor = FakeExecutor(lambda job: _result(job, status="succeeded", output="OK"))

    await run_heartbeat(executor, bus)

    assert await _types(db) == ["system.heartbeat_ok"]


async def test_run_heartbeat_publishes_failed_on_bad_status(db, bus):
    executor = FakeExecutor(lambda job: _result(job, status="failed", output="", error_type="Boom"))

    await run_heartbeat(executor, bus)

    assert await _types(db) == ["system.heartbeat_failed"]


async def test_run_heartbeat_publishes_failed_when_output_missing_ok(db, bus):
    executor = FakeExecutor(
        lambda job: _result(job, status="succeeded", output="not the right word")
    )

    await run_heartbeat(executor, bus)

    assert await _types(db) == ["system.heartbeat_failed"]


async def test_run_heartbeat_publishes_failed_when_executor_cannot_run(db, bus):
    """The heartbeat exists to catch an executor that cannot run: a raised error must
    produce a failure event, not escape with no event at all."""

    def cannot_run(job: JobSpec) -> JobResult:
        raise FileNotFoundError("no such executable")

    await run_heartbeat(FakeExecutor(cannot_run), bus)

    [(_, event)] = await events_after(db, after_seq=None)
    assert event.type == "system.heartbeat_failed"
    assert event.payload["error_type"] == "FileNotFoundError"


async def test_heartbeat_failure_leaks_neither_error_text_nor_output(db, bus, log_entries):
    marker = "sk-test-MARKER"

    def cannot_run(job: JobSpec) -> JobResult:
        raise RuntimeError(marker)

    await run_heartbeat(FakeExecutor(cannot_run), bus)
    bad = FakeExecutor(lambda job: _result(job, status="failed", output=marker, error_type="Boom"))
    await run_heartbeat(bad, bus)

    payloads = [e.payload for _, e in await events_after(db, after_seq=None)]
    assert len(payloads) == 2
    assert marker not in str(payloads)
    assert marker not in str(log_entries)
    assert payloads[1] == {
        "job_id": payloads[1]["job_id"],
        "status": "failed",
        "error_type": "Boom",
    }
