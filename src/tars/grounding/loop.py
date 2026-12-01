"""Check, retry once with feedback, then fall back. Every check is recorded."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from tars.core.errors import describe_error
from tars.grounding.citations import (
    CHECK_OUTPUT_WELL_FORMED,
    CheckResult,
    Citation,
    EvidenceItem,
    MalformedOutputError,
    check_citations,
)
from tars.grounding.recorder import GroundingRecorder

UNPARSED_REF = "unparsed"


@dataclass(frozen=True)
class GroundedOutcome[T]:
    value: T | None
    status: Literal["accepted", "recovered", "fallback"]
    checks: list[CheckResult]


def _feedback(result: CheckResult) -> str:
    detail = result.detail
    if result.check_type == CHECK_OUTPUT_WELL_FORMED:
        return "Your previous answer could not be parsed. Reply in the required format."
    lines = ["Your previous answer cited evidence incorrectly."]
    if detail.get("reason") == "no_citations":
        lines.append("It cited no evidence; cite the evidence ids that support each claim.")
    for evidence_id in detail.get("unknown_ids", []):
        lines.append(f"Unknown evidence id: {evidence_id}")
    for evidence_id in detail.get("misquotes", []):
        lines.append(f"Quote not found in evidence {evidence_id}")
    if detail.get("malformed_ids"):
        lines.append(f"{detail['malformed_ids']} citation(s) had a malformed evidence id.")
    lines.append(
        "Cite only given evidence ids and quote exactly, or say the evidence is not enough."
    )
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
) -> GroundedOutcome[T]:
    """Run `attempt(None)`; on a failed check run `attempt(feedback)` once; then fall back.

    Output that cannot be parsed (`MalformedOutputError` from `attempt` or `citations_of`)
    is a recorded failed check. Any other exception propagates: it is never read as a pass.
    """
    checks: list[CheckResult] = []
    feedback: str | None = None
    for number in (1, 2):
        value: T | None = None
        ref = UNPARSED_REF
        try:
            value = await attempt(feedback)
            ref = output_ref_of(value)
            result = check_citations(citations_of(value), evidence)
        except MalformedOutputError as exc:
            result = CheckResult(CHECK_OUTPUT_WELL_FORMED, False, {"error": describe_error(exc)})
        checks.append(result)
        await recorder.record(run_id, ref, number, result)
        if result.passed:
            return GroundedOutcome(value, "accepted" if number == 1 else "recovered", checks)
        feedback = _feedback(result)
    return GroundedOutcome(await fallback(list(checks)), "fallback", checks)
