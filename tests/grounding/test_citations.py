from tars.grounding.citations import (
    MAX_EVIDENCE_ID_LENGTH,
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
    r = check_citations([Citation("e1"), Citation("e2", "91 percent")], EV)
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
    r = check_citations([Citation("e1", "91 percent")], EV)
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
    ev = {"e1": EvidenceItem("other", "text")}
    assert check_citations([Citation("e1", "text")], ev).passed
    assert not check_citations([Citation("other")], ev).passed


def test_listed_failures_are_capped():
    r = check_citations([Citation(f"u{i}") for i in range(500)], EV)
    assert not r.passed and len(r.detail["unknown_ids"]) <= 50
    assert r.detail["unknown_total"] == 500


def test_normalise_ws_collapses_and_strips():
    assert normalise_ws("  a \t b\n\nc  ") == "a b c"
