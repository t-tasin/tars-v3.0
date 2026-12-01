import time

from tars.grounding.citations import (
    MAX_CITATIONS,
    MAX_EVIDENCE_ID_LENGTH,
    MIN_QUOTE_LENGTH,
    Citation,
    EvidenceItem,
    check_citations,
    normalise_ws,
)

EV = {
    "e1": EvidenceItem("e1", "The   service restarted\n at noon."),
    "e2": EvidenceItem("e2", "Disk usage is at 91 percent."),
}


def test_valid_citations_pass():
    r = check_citations([Citation("e1"), Citation("e2", "usage is at 91 percent")], EV)
    assert r.check_type == "citation_validity"
    assert r.passed and r.detail["unknown_ids"] == [] and r.detail["misquotes"] == []


def test_fabricated_citation_fails():  # GROUND-01
    r = check_citations([Citation("e9")], EV)
    assert not r.passed and r.detail["unknown_ids"] == ["e9"]


def test_one_fabricated_among_valid_fails():  # GROUND-01
    r = check_citations([Citation("e1"), Citation("e9"), Citation("e9")], EV)
    assert not r.passed and r.detail["unknown_ids"] == ["e9"]


def test_misquote_fails():  # GROUND-01
    r = check_citations([Citation("e2", "Disk usage is at 99 percent.")], EV)
    assert not r.passed and r.detail["misquotes"] == ["e2"] and r.detail["unknown_ids"] == []


def test_quote_matches_across_whitespace():  # GROUND-01
    r = check_citations([Citation("e1", "service restarted at   noon.")], EV)
    assert r.passed


def test_quote_must_belong_to_the_cited_item():  # GROUND-01
    r = check_citations([Citation("e1", "usage is at 91 percent")], EV)
    assert not r.passed and r.detail["misquotes"] == ["e1"]


def test_no_citation_fails():  # GROUND-01
    r = check_citations([], EV)
    assert not r.passed and r.detail["reason"] == "no_citations"


def test_empty_or_blank_quote_fails_closed():
    for quote in ("", "   \n"):
        r = check_citations([Citation("e1", quote)], EV)
        assert not r.passed and r.detail["misquotes"] == ["e1"]


def test_non_string_quote_fails_closed():
    r = check_citations([Citation("e1", 5)], EV)  # type: ignore[arg-type]
    assert not r.passed and r.detail["misquotes"] == ["e1"]


def test_malformed_ids_fail_without_being_echoed():
    bad = ["", "e1; DROP TABLE x", "e 1", "x" * (MAX_EVIDENCE_ID_LENGTH + 1), "é1", 7, None]
    r = check_citations([Citation(b) for b in bad], EV)  # type: ignore[arg-type]
    assert not r.passed
    assert r.detail["malformed_ids"] == len(bad)
    assert r.detail["unknown_ids"] == []
    assert "DROP" not in repr(r.detail)


def test_evidence_lookup_uses_mapping_key_not_item_id():
    ev = {"e1": EvidenceItem("other", "some longer text here")}
    assert check_citations([Citation("e1", "some longer text")], ev).passed
    assert not check_citations([Citation("other")], ev).passed


def test_listed_failures_are_capped():
    r = check_citations([Citation(f"u{i}") for i in range(MAX_CITATIONS)], EV)
    assert not r.passed and len(r.detail["unknown_ids"]) <= 50
    assert r.detail["unknown_total"] == MAX_CITATIONS


def test_normalise_ws_collapses_and_strips():
    assert normalise_ws("  a \t b\n\nc  ") == "a b c"


def test_trivial_quotes_fail():  # GROUND-01
    ev = {"e1": EvidenceItem("e1", "alpha beta gamma delta")}
    assert MIN_QUOTE_LENGTH == 12
    for quote in ("a", "ph", "alpha beta"):
        r = check_citations([Citation("e1", quote)], ev)
        assert not r.passed and r.detail["misquotes"] == ["e1"], quote
    assert check_citations([Citation("e1", "alpha beta gamma")], ev).passed


def test_quote_inside_a_word_fails():  # GROUND-01
    ev = {"e1": EvidenceItem("e1", "the unrestarted service failed")}
    for quote in ("restarted service", "unrestarted servic"):
        assert not check_citations([Citation("e1", quote)], ev).passed, quote
    assert check_citations([Citation("e1", "unrestarted service")], ev).passed


def test_word_boundary_found_at_a_later_occurrence():  # GROUND-01
    ev = {"e1": EvidenceItem("e1", "xdisk usage high; disk usage high")}
    assert check_citations([Citation("e1", "disk usage high")], ev).passed


def test_multiword_quote_across_line_breaks_and_nbsp():  # GROUND-01
    ev = {"e1": EvidenceItem("e1", "The service\r\nrestarted\u00a0at\n\n noon today.")}
    assert check_citations([Citation("e1", "service restarted at noon")], ev).passed


def test_too_many_citations_fail_unexamined():
    r = check_citations([Citation("e1")] * (MAX_CITATIONS + 1), EV)
    assert not r.passed and r.detail["too_many_citations"] == MAX_CITATIONS + 1
    assert r.detail["unknown_ids"] == [] and r.detail["misquotes"] == []
    assert check_citations([Citation("e1")] * MAX_CITATIONS, EV).passed


def test_many_citations_against_huge_evidence_are_fast():
    big = EvidenceItem("big", ("word " * 10 + "\n") * 80_000)
    assert len(big.text) > 4_000_000
    cites = [Citation("big", "word word word word")] * MAX_CITATIONS
    start = time.perf_counter()
    r = check_citations(cites, {"big": big})
    assert r.passed
    r = check_citations(cites + [Citation("big", "never present anywhere")], {"big": big})
    assert time.perf_counter() - start < 2.0
