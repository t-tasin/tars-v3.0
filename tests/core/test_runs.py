import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import select

from tars.core.bus import EventBus
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.models import RunRow, RunStageRow
from tars.core.runs import RunNotActiveError, RunRecorder
from tests.db.helpers import execute


@pytest.fixture
def recorder(db, bus, tracer) -> RunRecorder:
    return RunRecorder(db, bus, tracer=tracer)


async def _run(db, run_id) -> RunRow:
    async with db.session() as session:
        return await session.get(RunRow, run_id)


async def _stages(db, run_id) -> list[RunStageRow]:
    async with db.session() as session:
        result = await session.execute(
            select(RunStageRow).where(RunStageRow.run_id == run_id).order_by(RunStageRow.started_at)
        )
        return list(result.scalars())


async def _insert_llm_call(db_as, run_id, usd: str) -> None:
    await execute(
        db_as("tars_gateway"),
        "INSERT INTO llm_calls(run_id, purpose, provider, model, usd, price_version, trace_id,"
        " status) VALUES (:run, 'test', 'p', 'm', :usd, 'v1', :trace, 'ok')",
        run=run_id,
        usd=Decimal(usd),
        trace="b" * 32,
    )


async def test_start_run_writes_a_running_row_and_emits_run_started(recorder, db):  # OBS-05
    run = await recorder.start_run("demo", "test", subject_ref="item-1", config_hash="abc")

    row = await _run(db, run)
    assert (row.agent, row.kind, row.subject_ref, row.config_hash) == (
        "demo",
        "test",
        "item-1",
        "abc",
    )
    assert row.status == "running" and row.ended_at is None
    assert row.total_usd == Decimal(0)
    [(_, event)] = await events_after(db, after_seq=None, run_id=run)
    assert event.type == "run.started"
    assert event.payload == {"agent": "demo", "kind": "test"}


async def test_stage_context_records_transitions_and_events(recorder, db):  # OBS-05
    run = await recorder.start_run("demo", "test")
    before = datetime.now(UTC)

    async with recorder.stage(run, "fetch"):
        pass

    [stage] = await _stages(db, run)
    assert stage.stage == "fetch" and stage.status == "succeeded"
    assert stage.started_at >= before.replace(microsecond=0)
    assert stage.ended_at is not None and stage.ended_at >= stage.started_at
    assert stage.stop_reason is None
    events = await events_after(db, after_seq=None, run_id=run)
    assert [e.type for _, e in events] == ["run.started", "run.stage_started", "run.stage_finished"]
    started, finished = events[1][1], events[2][1]
    assert started.payload == {"stage": "fetch"}
    assert finished.payload["stage"] == "fetch" and finished.payload["status"] == "succeeded"
    assert started.trace_id == finished.trace_id == stage.trace_id
    assert events[1][0] < events[2][0]


async def test_stage_is_running_while_the_block_executes(recorder, db):  # OBS-05
    run = await recorder.start_run("demo", "test")

    async with recorder.stage(run, "work"):
        [stage] = await _stages(db, run)
        assert stage.status == "running" and stage.ended_at is None


async def test_failed_stage_records_stop_reason(recorder, db):  # OBS-05
    run = await recorder.start_run("demo", "test")

    with pytest.raises(ValueError, match="bad input"):
        async with recorder.stage(run, "parse"):
            raise ValueError("bad input")

    [stage] = await _stages(db, run)
    assert stage.status == "failed" and stage.stop_reason == "ValueError"
    assert stage.ended_at is not None
    events = await events_after(db, after_seq=None, run_id=run)
    finished = events[-1][1]
    assert finished.type == "run.stage_finished"
    assert finished.payload["status"] == "failed"
    assert finished.payload["stop_reason"] == "ValueError"


async def test_stages_run_in_sequence_are_recorded_in_order(recorder, db):  # OBS-05
    run = await recorder.start_run("demo", "test")

    for name in ("one", "two", "three"):
        async with recorder.stage(run, name):
            pass

    assert [s.stage for s in await _stages(db, run)] == ["one", "two", "three"]


@pytest.mark.parametrize("role", ["tars_pipeline", "tars_evals"])
async def test_finish_run_sets_status_end_time_and_total_from_llm_calls(db_as, redis, role):
    recorder = RunRecorder(db_as(role), EventBus(redis, db_as(role)))
    run = await recorder.start_run("demo", "test")
    await _insert_llm_call(db_as, run, "0.100000")
    await _insert_llm_call(db_as, run, "0.000001")
    await _insert_llm_call(db_as, uuid4(), "5")  # another run's spend is not counted

    await recorder.finish_run(run, "succeeded")

    row = await _run(db_as(role), run)
    assert row.status == "succeeded" and row.ended_at is not None
    assert row.total_usd == Decimal("0.100001")
    events = await events_after(db_as(role), after_seq=None, run_id=run)
    finished = events[-1][1]
    assert finished.type == "run.finished"
    assert finished.payload == {"status": "succeeded", "total_usd": "0.100001", "stop_reason": None}


async def test_finish_run_with_no_llm_calls_totals_zero(recorder, db):
    run = await recorder.start_run("demo", "test")

    await recorder.finish_run(run, "stopped", stop_reason="kill_switch")

    row = await _run(db, run)
    assert row.status == "stopped" and row.total_usd == Decimal(0)
    finished = (await events_after(db, after_seq=None, run_id=run))[-1][1]
    assert finished.payload["stop_reason"] == "kill_switch"


async def test_finish_run_twice_is_refused_and_emits_one_event(recorder, db):
    run = await recorder.start_run("demo", "test")
    await recorder.finish_run(run, "failed", stop_reason="boom")

    with pytest.raises(RunNotActiveError):
        await recorder.finish_run(run, "succeeded")

    assert (await _run(db, run)).status == "failed"
    types = [e.type for _, e in await events_after(db, after_seq=None, run_id=run)]
    assert types.count("run.finished") == 1


async def test_finish_unknown_run_is_refused(recorder):
    with pytest.raises(RunNotActiveError):
        await recorder.finish_run(uuid4(), "succeeded")


def _stage_span(exporter, name):
    [span] = [s for s in exporter.get_finished_spans() if s.name == f"stage {name}"]
    return span


async def test_stage_span_and_events_share_trace_id(recorder, in_memory_exporter, db):  # OBS-02
    run = await recorder.start_run("demo", "test")

    async with recorder.stage(run, "s1"):
        await recorder._bus.publish(Event(type="demo.inside", source="t", run_id=run, payload={}))

    span = _stage_span(in_memory_exporter, "s1")
    expected = format(span.context.trace_id, "032x")
    events = await events_after(db, after_seq=None, run_id=run)
    by_type = {e.type: e for _, e in events}
    assert by_type["run.stage_started"].trace_id == expected
    assert by_type["demo.inside"].trace_id == expected
    assert by_type["run.stage_finished"].trace_id == expected
    assert (await _stages(db, run))[0].trace_id == expected
    assert dict(span.attributes)["tars.run_id"] == str(run)


async def test_a_failed_stage_marks_its_span_failed_without_the_message(
    recorder, in_memory_exporter
):  # OBS-02
    run = await recorder.start_run("demo", "test")

    with pytest.raises(ValueError):
        async with recorder.stage(run, "boom"):
            raise ValueError("sk-test-MARKER")

    span = _stage_span(in_memory_exporter, "boom")
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "ValueError"
    assert "MARKER" not in span.to_json()


async def test_two_stages_get_distinct_trace_ids(recorder, db):  # OBS-02
    run = await recorder.start_run("demo", "test")

    async with recorder.stage(run, "a"):
        pass
    async with recorder.stage(run, "b"):
        pass

    first, second = await _stages(db, run)
    assert first.trace_id != second.trace_id


async def test_events_in_a_stage_share_its_trace_id_without_any_provider(db, bus):  # OBS-02
    recorder = RunRecorder(db, bus)  # the process-wide tracer: no SDK provider installed
    run = await recorder.start_run("demo", "test")

    async with recorder.stage(run, "s1"):
        await bus.publish(Event(type="demo.inside", source="t", run_id=run, payload={}))
        await bus.publish(Event(type="demo.inside", source="t", run_id=run, payload={}))

    events = await events_after(db, after_seq=None, run_id=run)
    ids = {e.trace_id for _, e in events if e.type != "run.started"}
    assert len(ids) == 1
    assert (await _stages(db, run))[0].trace_id in ids


async def test_nested_stages_share_one_trace(recorder, db, in_memory_exporter):  # OBS-02
    run = await recorder.start_run("demo", "test")

    async with recorder.stage(run, "outer"), recorder.stage(run, "inner"):
        pass

    outer, inner = sorted(await _stages(db, run), key=lambda s: s.stage, reverse=True)
    assert outer.stage == "outer" and outer.trace_id == inner.trace_id


async def test_nested_stages_share_one_id_without_any_provider(db, bus):  # OBS-02
    recorder = RunRecorder(db, bus)
    run = await recorder.start_run("demo", "test")

    async with recorder.stage(run, "outer"), recorder.stage(run, "inner"):
        await bus.publish(Event(type="demo.inside", source="t", run_id=run, payload={}))

    stages = await _stages(db, run)
    [inside] = [
        e for _, e in await events_after(db, after_seq=None, run_id=run) if e.type == "demo.inside"
    ]
    assert len({s.trace_id for s in stages}) == 1
    assert inside.trace_id == stages[0].trace_id


async def test_concurrent_stages_keep_separate_trace_ids(db, bus):  # OBS-02
    recorder = RunRecorder(db, bus)
    run_a = await recorder.start_run("demo", "test")
    run_b = await recorder.start_run("demo", "test")
    gate = asyncio.Event()

    async def stage(run, name):
        async with recorder.stage(run, name):
            gate.set()
            await asyncio.sleep(0)
            await bus.publish(Event(type="demo.inside", source="t", run_id=run, payload={}))

    await asyncio.gather(stage(run_a, "a"), stage(run_b, "b"))

    for run in (run_a, run_b):
        events = await events_after(db, after_seq=None, run_id=run)
        inside = [e for _, e in events if e.type != "run.started"]
        assert len({e.trace_id for e in inside}) == 1
    [a] = await _stages(db, run_a)
    [b] = await _stages(db, run_b)
    assert a.trace_id != b.trace_id
