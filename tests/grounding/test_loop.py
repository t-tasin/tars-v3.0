from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.models import EventRow, GroundingCheckRow
from tars.grounding.citations import Citation, EvidenceItem, MalformedOutputError
from tars.grounding.loop import GroundedOutcome, grounded_call
from tars.grounding.recorder import CheckResult, GroundingRecorder

EV = {"e1": EvidenceItem("e1", "alpha beta"), "e2": EvidenceItem("e2", "gamma")}
RUN = uuid4()


@dataclass
class Out:
    ref: str
    cites: list[Citation]


BAD = Out("o-bad", [Citation("e9")])
GOOD = Out("o-good", [Citation("e1", "alpha")])


@pytest.fixture
def recorder(db: Database, bus: EventBus) -> GroundingRecorder:
    return GroundingRecorder(db, bus)


def scripted(
    outputs: Sequence[Out | BaseException], calls: list[str | None]
) -> Callable[[str | None], Awaitable[Out]]:
    queue = list(outputs)

    async def attempt(feedback: str | None) -> Out:
        calls.append(feedback)
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    return attempt


def returns(value: Out | None) -> Callable[[list[CheckResult]], Awaitable[Out | None]]:
    async def fallback(_checks: list[CheckResult]) -> Out | None:
        return value

    return fallback


async def run(
    recorder: GroundingRecorder,
    outputs: Sequence[Out | BaseException],
    calls: list[str | None],
    fallback: Callable[[list[CheckResult]], Awaitable[Out | None]] | None = None,
    run_id: UUID | None = RUN,
) -> GroundedOutcome[Out]:
    return await grounded_call(
        attempt=scripted(outputs, calls),
        citations_of=lambda o: o.cites,
        evidence=EV,
        recorder=recorder,
        run_id=run_id,
        output_ref_of=lambda o: o.ref,
        fallback=fallback or returns(None),
    )


async def grounding_rows(db: Database, run_id: UUID | None) -> list[GroundingCheckRow]:
    async with db.session() as session:
        result = await session.execute(
            select(GroundingCheckRow)
            .where(GroundingCheckRow.run_id == run_id)
            .order_by(GroundingCheckRow.attempt, GroundingCheckRow.created_at)
        )
        return list(result.scalars())


async def test_first_attempt_accepted(recorder: GroundingRecorder):
    calls: list[str | None] = []
    out = await run(recorder, [GOOD], calls)
    assert out.status == "accepted" and out.value == GOOD and calls == [None]
    assert [c.passed for c in out.checks] == [True]


async def test_reject_retry_once_then_recover(recorder: GroundingRecorder):  # GROUND-03
    calls: list[str | None] = []
    out = await run(recorder, [BAD, GOOD], calls)
    assert out.status == "recovered" and out.value == GOOD
    assert calls[0] is None and calls[1] is not None and "e9" in calls[1]
    assert [c.passed for c in out.checks] == [False, True]


async def test_feedback_states_misquotes(recorder: GroundingRecorder):  # GROUND-03
    calls: list[str | None] = []
    bad = Out("o", [Citation("e1", "nowhere"), Citation("e8")])
    await run(recorder, [bad, GOOD], calls)
    assert calls[1] is not None and "e8" in calls[1] and "e1" in calls[1]
    assert "nowhere" not in calls[1]


async def test_two_failures_drop_to_fallback(recorder: GroundingRecorder):  # GROUND-03
    calls: list[str | None] = []
    out = await run(recorder, [BAD, BAD], calls, fallback=returns(None))
    assert out.status == "fallback" and out.value is None and len(calls) == 2
    assert [c.passed for c in out.checks] == [False, False]


async def test_fallback_value_is_returned_and_sees_the_checks(recorder: GroundingRecorder):
    seen: list[list[CheckResult]] = []
    safe = Out("insufficient", [])

    async def fallback(checks: list[CheckResult]) -> Out | None:
        seen.append(list(checks))
        return safe

    out = await run(recorder, [BAD, BAD], [], fallback=fallback)
    assert out.status == "fallback" and out.value is safe and len(seen[0]) == 2


async def test_no_third_attempt_even_after_retry_fails(recorder: GroundingRecorder):  # GROUND-03
    calls: list[str | None] = []
    out = await run(recorder, [BAD, BAD, GOOD], calls)
    assert out.status == "fallback" and len(calls) == 2


async def test_empty_citation_list_is_a_failure_not_a_pass(recorder: GroundingRecorder):
    calls: list[str | None] = []
    out = await run(recorder, [Out("o", []), GOOD], calls)
    assert out.status == "recovered" and calls[1] is not None


async def test_malformed_output_is_a_typed_failure_then_retried(
    db: Database, recorder: GroundingRecorder
):
    calls: list[str | None] = []
    out = await run(recorder, [MalformedOutputError("not json"), GOOD], calls)
    assert out.status == "recovered"
    assert out.checks[0].check_type == "output_well_formed" and not out.checks[0].passed
    rows = await grounding_rows(db, RUN)
    assert [r.check_type for r in rows] == ["output_well_formed", "citation_validity"]
    assert "not json" not in repr(rows[0].detail)


async def test_malformed_twice_falls_back(recorder: GroundingRecorder):
    calls: list[str | None] = []
    out = await run(recorder, [MalformedOutputError(), MalformedOutputError()], calls)
    assert out.status == "fallback" and out.value is None


async def test_unexpected_exception_propagates_and_is_not_a_pass(recorder: GroundingRecorder):
    with pytest.raises(RuntimeError):
        await run(recorder, [RuntimeError("boom")], [])


async def test_citation_extraction_error_is_malformed_not_a_pass(recorder: GroundingRecorder):
    def broken(_o: Out) -> list[Citation]:
        raise MalformedOutputError("no citations field")

    async def attempt(_f: str | None) -> Out:
        return GOOD

    out = await grounded_call(
        attempt=attempt,
        citations_of=broken,
        evidence=EV,
        recorder=recorder,
        run_id=None,
        output_ref_of=lambda o: o.ref,
        fallback=returns(None),
    )
    assert out.status == "fallback"


async def test_every_check_recorded(db: Database, recorder: GroundingRecorder):  # GROUND-09
    await run(recorder, [BAD, GOOD], [])
    rows = await grounding_rows(db, RUN)
    assert [r.passed for r in rows] == [False, True]
    assert [r.attempt for r in rows] == [1, 2]
    assert [r.output_ref for r in rows] == ["o-bad", "o-good"]
    assert rows[0].detail["unknown_ids"] == ["e9"]


async def test_failures_both_recorded_before_fallback(db: Database, recorder: GroundingRecorder):
    await run(recorder, [BAD, BAD], [])
    assert [r.passed for r in await grounding_rows(db, RUN)] == [False, False]


async def test_recording_emits_event_without_free_text(
    db: Database, recorder: GroundingRecorder
):  # OBS-05
    run_id = uuid4()
    await run(recorder, [BAD, GOOD], [], run_id=run_id)
    async with db.session() as session:
        events = list(
            (
                await session.execute(
                    select(EventRow).where(EventRow.run_id == run_id).order_by(EventRow.seq)
                )
            ).scalars()
        )
    assert [e.type for e in events] == ["grounding.check_recorded"] * 2
    assert [e.payload["passed"] for e in events] == [False, True]
    assert events[0].payload["check_type"] == "citation_validity"
    assert events[0].payload["attempt"] == 1


async def test_record_redacts_stored_text(db: Database, recorder: GroundingRecorder):
    run_id = uuid4()
    await recorder.record(
        run_id,
        "ref mail alice@example.com",
        1,
        CheckResult("citation_validity", False, {"note": "call +14155550100"}),
    )
    (row,) = await grounding_rows(db, run_id)
    assert "alice@example.com" not in row.output_ref
    assert "4155550100" not in repr(row.detail)


async def test_record_rejects_bad_attempt(recorder: GroundingRecorder):
    with pytest.raises(ValueError):
        await recorder.record(None, "o", 0, CheckResult("citation_validity", True, {}))
