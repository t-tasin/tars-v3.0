"""Citation checks: every evidence id a model cites must exist in the evidence it was given.

Model output is data. Identifiers taken from it are validated (type, length, character set)
before any lookup, and a citation that cannot be verified counts as invalid. A result never
carries model-written free text: only evidence ids that exist in the mapping, validated
unknown ids, and counts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

CHECK_CITATION_VALIDITY = "citation_validity"
CHECK_OUTPUT_WELL_FORMED = "output_well_formed"

MAX_EVIDENCE_ID_LENGTH = 128
MAX_QUOTE_LENGTH = 300  # after normalise_ws
MAX_RAW_QUOTE_LENGTH = 2_000  # before normalising, so normalising costs a fixed amount
MAX_OCCURRENCES_EXAMINED = 2_000  # per citation
MAX_TOTAL_OCCURRENCES = 20_000  # across one check_citations call
MAX_LISTED = 50
MAX_CITATIONS = 64
MIN_QUOTE_LENGTH = 12

_ID_PATTERN = re.compile(r"[A-Za-z0-9_.:\-]+")
_WS = re.compile(r"\s+")


class MalformedOutputError(Exception):
    """Raised when model output cannot be parsed into the expected shape."""


@dataclass(frozen=True)
class EvidenceItem:
    id: str
    text: str


@dataclass(frozen=True)
class Citation:
    evidence_id: str
    quote: str | None = None


@dataclass(frozen=True)
class CheckResult:
    check_type: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)


def normalise_ws(s: str) -> str:
    """Collapse every run of whitespace to one space and strip the ends."""
    return _WS.sub(" ", s).strip()


def _valid_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_EVIDENCE_ID_LENGTH
        and _ID_PATTERN.fullmatch(value) is not None
    )


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


class _Budget:
    """Occurrences still allowed across one call (the unit of work: one comparison of the
    quote against the evidence). Evidence size is not model-chosen; the quote is bounded."""

    def __init__(self, total: int) -> None:
        self.left = total


def _quote_found(quote: object, normalised_text: str, budget: _Budget) -> tuple[bool, bool]:
    """(found, capped). Found: a verbatim occurrence of at least MIN_QUOTE_LENGTH and at most
    MAX_QUOTE_LENGTH characters, starting and ending on word boundaries, in text already
    passed through `normalise_ws`. Capped: gave up (counts as not found) because too many
    occurrences were examined, for this citation or for the whole call."""
    if not isinstance(quote, str) or len(quote) > MAX_RAW_QUOTE_LENGTH:
        return False, False
    needle = normalise_ws(quote)
    if not MIN_QUOTE_LENGTH <= len(needle) <= MAX_QUOTE_LENGTH:
        return False, False
    examined = 0
    pos = 0
    while True:
        start = normalised_text.find(needle, pos)
        if start == -1:
            return False, False
        if examined >= MAX_OCCURRENCES_EXAMINED or budget.left <= 0:
            return False, True
        examined += 1
        budget.left -= 1
        end = start + len(needle)
        before_ok = start == 0 or not _is_word_char(normalised_text[start - 1])
        after_ok = end == len(normalised_text) or not _is_word_char(normalised_text[end])
        if before_ok and after_ok:
            return True, False
        pos = start + 1


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def check_citations(
    citations: Sequence[Citation], evidence: Mapping[str, EvidenceItem]
) -> CheckResult:
    """Fail on no citations, a malformed or unknown id, or a quote absent from its item."""
    if len(citations) > MAX_CITATIONS:
        return CheckResult(
            CHECK_CITATION_VALIDITY,
            False,
            {
                "citation_count": len(citations),
                "too_many_citations": len(citations),
                "malformed_ids": 0,
                "unknown_ids": [],
                "unknown_total": 0,
                "misquotes": [],
                "misquotes_total": 0,
                "occurrences_capped": 0,
            },
        )
    normalised: dict[str, str] = {}
    budget = _Budget(MAX_TOTAL_OCCURRENCES)
    capped = 0
    malformed = 0
    unknown: list[str] = []
    misquotes: list[str] = []
    for citation in citations:
        cited = getattr(citation, "evidence_id", None)
        if not _valid_id(cited):
            malformed += 1
            continue
        item = evidence.get(cited)
        if item is None:
            unknown.append(cited)
            continue
        quote = getattr(citation, "quote", None)
        if quote is None:
            continue
        if cited not in normalised:
            normalised[cited] = normalise_ws(item.text)
        found, was_capped = _quote_found(quote, normalised[cited], budget)
        if not found:
            misquotes.append(cited)
            capped += was_capped
    unknown = _unique(unknown)
    misquotes = _unique(misquotes)
    detail: dict[str, Any] = {
        "citation_count": len(citations),
        "malformed_ids": malformed,
        "unknown_ids": unknown[:MAX_LISTED],
        "unknown_total": len(unknown),
        "misquotes": misquotes[:MAX_LISTED],
        "misquotes_total": len(misquotes),
        "occurrences_capped": capped,
    }
    if not citations:
        detail["reason"] = "no_citations"
    passed = bool(citations) and not malformed and not unknown and not misquotes
    return CheckResult(CHECK_CITATION_VALIDITY, passed, detail)
