from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.models import EventRow, GroundingCheckRow
from tars.grounding.citations import MAX_CITATIONS, Citation, EvidenceItem, MalformedOutputError
from tars.grounding.loop import GroundedOutcome, grounded_call
from tars.grounding.recorder import CheckResult, GroundingRecorder

EV = {"e1": EvidenceItem("e1", "alpha beta gamma delta"), "e2": EvidenceItem("e2", "gamma")}
RUN = uuid4()


@dataclass
class Out:
    ref: str
    cites: list[Citation]


BAD = Out("o-bad", [Citation("e9")])
GOOD = Out("o-good", [Citation("e1", "alpha beta gamma")])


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
    abstained_of: Callable[[Out], bool] | None = None,
) -> GroundedOutcome[Out]:
    return await grounded_call(
        attempt=scripted(outputs, calls),
        citations_of=lambda o: o.cites,
        evidence=EV,
        recorder=recorder,
        run_id=run_id,
        output_ref_of=lambda o: o.ref,
        fallback=fallback or returns(None),
        abstained_of=abstained_of,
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
    assert "not enough" not in calls[1]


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
    assert [c.check_type for c in out.checks] == ["output_well_formed"] * 2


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
    assert all(set(e.payload) == {"check_type", "passed", "attempt", "output_ref"} for e in events)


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
    async with db.session() as session:
        (event,) = (
            await session.execute(select(EventRow).where(EventRow.run_id == run_id))
        ).scalars()
    assert "alice@example.com" not in repr(event.payload)


async def test_record_rejects_bad_attempt(recorder: GroundingRecorder):
    with pytest.raises(ValueError):
        await recorder.record(None, "o", 0, CheckResult("citation_validity", True, {}))


ABSTAIN = Out("o-abstain", [])
abstains = lambda o: o.ref == "o-abstain"  # noqa: E731


async def test_abstention_is_recorded_and_returned(db: Database, recorder: GroundingRecorder):
    calls: list[str | None] = []
    out = await run(recorder, [ABSTAIN], calls, abstained_of=abstains)
    assert out.status == "insufficient_evidence" and out.value is ABSTAIN and calls == [None]
    (row,) = await grounding_rows(db, RUN)
    assert row.check_type == "abstention" and row.passed and row.detail == {"abstained": True}
    async with db.session() as session:
        events = list((await session.execute(select(EventRow))).scalars())
    assert [e.type for e in events] == ["grounding.check_recorded"]


async def test_abstain_and_cite_fails_and_is_retried(db: Database, recorder: GroundingRecorder):
    both = Out("o-abstain", [Citation("e1", "alpha beta gamma")])
    calls: list[str | None] = []
    out = await run(recorder, [both, GOOD], calls, abstained_of=abstains)
    assert out.status == "recovered" and out.value is GOOD
    assert out.checks[0].check_type == "output_well_formed" and not out.checks[0].passed
    assert calls[1] is not None and "abstain" in calls[1]


async def test_abstain_and_cite_twice_falls_back(recorder: GroundingRecorder):
    both = Out("o-abstain", [Citation("e1")])
    out = await run(recorder, [both, both], [], abstained_of=abstains)
    assert out.status == "fallback"


async def test_feedback_offers_abstention_only_when_enabled(recorder: GroundingRecorder):
    off: list[str | None] = []
    await run(recorder, [BAD, GOOD], off)
    on: list[str | None] = []
    await run(recorder, [BAD, GOOD], on, abstained_of=abstains)
    assert off[1] is not None and on[1] is not None
    assert "not enough" not in off[1] and "not enough" in on[1]


async def test_uncited_answer_still_fails_without_abstained_of(recorder: GroundingRecorder):
    out = await run(recorder, [ABSTAIN, ABSTAIN], [])
    assert out.status == "fallback"


async def test_abstention_on_second_attempt(db: Database, recorder: GroundingRecorder):
    out = await run(recorder, [BAD, ABSTAIN], [], abstained_of=abstains)
    assert out.status == "insufficient_evidence" and out.value is ABSTAIN
    rows = await grounding_rows(db, RUN)
    assert [(r.check_type, r.passed, r.attempt) for r in rows] == [
        ("citation_validity", False, 1),
        ("abstention", True, 2),
    ]


async def test_feedback_says_how_many_ids_were_cut(recorder: GroundingRecorder):
    many = Out("o", [Citation(f"u{i}") for i in range(60)])
    calls: list[str | None] = []
    await run(recorder, [many, GOOD], calls)
    assert calls[1] is not None and "10 more" in calls[1]
    assert "u55" not in calls[1]


async def test_non_bool_abstention_signal_is_malformed(db: Database, recorder: GroundingRecorder):
    out = await run(recorder, [ABSTAIN, GOOD], [], abstained_of=lambda o: "false")  # type: ignore[arg-type,return-value]
    assert out.checks[0].check_type == "output_well_formed" and not out.checks[0].passed
    assert out.status == "fallback" and len(out.checks) == 2
    assert all(c.check_type != "abstention" for c in out.checks)


async def test_non_bool_abstention_twice_falls_back(recorder: GroundingRecorder):
    out = await run(recorder, [ABSTAIN, ABSTAIN], [], abstained_of=lambda o: 1)  # type: ignore[arg-type,return-value]
    assert out.status == "fallback"


async def test_too_many_citations_feedback_states_the_limit(recorder: GroundingRecorder):
    many = Out("o", [Citation("e1")] * (MAX_CITATIONS + 1))
    calls: list[str | None] = []
    await run(recorder, [many, GOOD], calls)
    assert calls[1] is not None and str(MAX_CITATIONS) in calls[1]
