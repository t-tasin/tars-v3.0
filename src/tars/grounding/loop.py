"""Check, retry once with feedback, then fall back. Every check is recorded."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from tars.core.errors import describe_error
from tars.grounding.citations import (
    CHECK_OUTPUT_WELL_FORMED,
    MAX_CITATIONS,
    CheckResult,
    Citation,
    EvidenceItem,
    MalformedOutputError,
    check_citations,
)
from tars.grounding.recorder import GroundingRecorder

UNPARSED_REF = "unparsed"
CHECK_ABSTENTION = "abstention"
ABSTAINED_AND_CITED = "abstained_and_cited"


@dataclass(frozen=True)
class GroundedOutcome[T]:
    """Result of `grounded_call`. An `insufficient_evidence` outcome carries the model's own
    unverified output: it is a statement that the evidence does not suffice, not an answer,
    and must not be used or shown as one."""

    value: T | None
    status: Literal["accepted", "recovered", "fallback", "insufficient_evidence"]
    checks: list[CheckResult]


def _id_lines(prefix: str, detail: dict[str, Any], listed: str, total: str) -> list[str]:
    ids = detail.get(listed, [])
    lines = [f"{prefix}: {evidence_id}" for evidence_id in ids]
    extra = detail.get(total, 0) - len(ids)
    if extra > 0:
        lines.append(f"{prefix}: {extra} more")
    return lines


def _feedback(result: CheckResult, abstention_offered: bool) -> str:
    detail = result.detail
    if result.check_type == CHECK_OUTPUT_WELL_FORMED:
        if detail.get("error") == ABSTAINED_AND_CITED:
            return "Your previous answer both abstained and cited evidence. Do one or the other."
        return "Your previous answer could not be parsed. Reply in the required format."
    lines = ["Your previous answer cited evidence incorrectly."]
    if detail.get("too_many_citations"):
        lines.append(f"It cited too many items; cite at most {MAX_CITATIONS}.")
    if detail.get("reason") == "no_citations":
        lines.append("It cited no evidence; cite the evidence ids that support each claim.")
    lines += _id_lines("Unknown evidence id", detail, "unknown_ids", "unknown_total")
    lines += _id_lines("Quote not found in evidence", detail, "misquotes", "misquotes_total")
    if detail.get("malformed_ids"):
        lines.append(f"{detail['malformed_ids']} citation(s) had a malformed evidence id.")
    lines.append("Cite only given evidence ids and quote exactly.")
    if abstention_offered:
        lines.append("If the evidence is not enough, say so by abstaining, without citations.")
    return "\n".join(lines)


async def grounded_call[T](
    *,
    attempt: Callable[[str | None], Awaitable[T]],
    citations_of: Callable[[T], Sequence[Citation]],
    evidence: Mapping[str, EvidenceItem],
    recorder: GroundingRecorder,
    run_id: UUID | None,
    output_ref_of: Callable[[T], str],
    fallback: Callable[[list[CheckResult]], Awaitable[T | None]],
    abstained_of: Callable[[T], bool] | None = None,
) -> GroundedOutcome[T]:
    """Run `attempt(None)`; on a failed check run `attempt(feedback)` once; then fall back.

    Output that cannot be parsed (`MalformedOutputError` from `attempt`, `citations_of` or
    `abstained_of`) is a recorded failed check. Any other exception propagates: it is never
    read as a pass. When `abstained_of` is given, an abstaining output that cites nothing is
    a passed `abstention` check and the outcome is `insufficient_evidence`; one that also
    cites is a failed `output_well_formed` check. `abstained_of` must return a real `bool`;
    any other value is malformed output. The value of an `insufficient_evidence` outcome is
    the model's unverified output and must not be treated as an answer.
    """
    checks: list[CheckResult] = []
    feedback: str | None = None
    for number in (1, 2):
        value: T | None = None
        ref = UNPARSED_REF
        abstained = False
        try:
            value = await attempt(feedback)
            ref = output_ref_of(value)
            citations = citations_of(value)
            abstained = False
            if abstained_of is not None:
                signal = abstained_of(value)
                if not isinstance(signal, bool):
                    raise MalformedOutputError("abstention signal is not a bool")
                abstained = signal
            if not abstained:
                result = check_citations(citations, evidence)
            elif len(citations) > 0:
                result = CheckResult(
                    CHECK_OUTPUT_WELL_FORMED, False, {"error": ABSTAINED_AND_CITED}
                )
            else:
                result = CheckResult(CHECK_ABSTENTION, True, {"abstained": True})
        except MalformedOutputError as exc:
            result = CheckResult(CHECK_OUTPUT_WELL_FORMED, False, {"error": describe_error(exc)})
        checks.append(result)
        await recorder.record(run_id, ref, number, result)
        if result.passed:
            if abstained:
                return GroundedOutcome(value, "insufficient_evidence", checks)
            return GroundedOutcome(value, "accepted" if number == 1 else "recovered", checks)
        feedback = _feedback(result, abstained_of is not None)
    return GroundedOutcome(await fallback(list(checks)), "fallback", checks)
