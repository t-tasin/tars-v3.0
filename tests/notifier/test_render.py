"""Turning a notification row into an email: the facts, the alert templates, and safety of
event-derived text (it is data, shown as plain text, and can never add mail headers)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from tars.core.models import NotificationRow
from tars.notifier.render import render

CYCLE_START = datetime(2031, 3, 2, tzinfo=UTC)

THRESHOLD_PAYLOAD: dict[str, Any] = {
    "threshold": "0.75",
    "cycle_start": "2031-03-02T00:00:00+00:00",
    "cycle_end": "2031-04-05T00:00:00+00:00",
    "cycle_confirmed": True,
    "spend_usd": "75.000000",
    "credit_usd": "100",
    "daily_burn_usd": "5",
    "projected_exhaustion": "2031-03-22",
    "by_line": {
        "autopilot_live": "30.5",
        "replay_evaluations": "20",
        "experiments": "10",
        "trader": "5.25",
        "reserve": "9.25",
    },
}

BOUNDARY_PAYLOAD = {
    "kind": "cycle_boundary_unconfirmed",
    "charging_start": "2031-03-02T00:00:00+00:00",
    "charging_end": "2031-04-05T00:00:00+00:00",
    "proposed_start": "2031-04-05T00:00:00+00:00",
    "proposed_end": "2031-05-05T00:00:00+00:00",
}


def threshold_row(threshold: float = 0.75, **changes: Any) -> NotificationRow:
    payload = {**THRESHOLD_PAYLOAD, "threshold": str(threshold), **changes}
    return NotificationRow(
        id=uuid4(),
        kind="credit_threshold",
        threshold=Decimal(str(threshold)),
        cycle_start=CYCLE_START,
        payload=payload,
    )


def alert_row(kind: str, payload: dict[str, Any] | None = None) -> NotificationRow:
    return NotificationRow(
        id=uuid4(), kind="alert:" + kind, payload={"kind": kind, **(payload or {})}
    )


def body_of(row: NotificationRow) -> str:
    return render(row).get_content()


def test_threshold_email_states_required_fields():  # COST-09
    body = body_of(threshold_row(0.75))
    for expected in [
        "Spend to date: $75.00",
        "Daily burn: $5.00",
        "Projected exhaustion: 2031-03-22",
        "autopilot_live: $30.50",
        "replay_evaluations: $20.00",
        "experiments: $10.00",
        "trader: $5.25",
        "reserve: $9.25",
        "Cycle end: 2031-04-05",
    ]:
        assert expected in body


def test_threshold_subject_names_the_percentage_and_the_cycle():
    assert render(threshold_row(0.75))["Subject"] == (
        "TARS credit at 75% for cycle starting 2031-03-02"
    )
    assert render(threshold_row(0.5))["Subject"].startswith("TARS credit at 50% for")
    assert render(threshold_row(0.9))["Subject"].startswith("TARS credit at 90% for")


def test_projection_none_is_written_in_words():
    body = body_of(threshold_row(projected_exhaustion=None))
    assert "Projected exhaustion: not before the cycle ends" in body


def test_unconfirmed_cycle_is_stated_and_a_confirmed_one_is_not():
    assert "Cycle end not yet confirmed by the owner" in body_of(
        threshold_row(cycle_confirmed=False)
    )
    assert "not yet confirmed" not in body_of(threshold_row(cycle_confirmed=True))


def test_money_is_formatted_from_decimals_with_cents_rounded_half_up():
    body = body_of(threshold_row(spend_usd="75.005", daily_burn_usd="4.994999"))
    assert "Spend to date: $75.01" in body and "Daily burn: $4.99" in body


def test_threshold_message_is_plain_text():
    message = render(threshold_row())
    assert message.get_content_type() == "text/plain"


@pytest.mark.parametrize(
    "kind",
    [
        "reconciliation_gap",
        "orphaned_reservation",
        "provider_budget_exhausted",
        "provider_key_rejected",
        "reconciliation_unavailable",
        "spend_outside_tars_workspace",
        "backup_copy_failed",
        "cycle_boundary_unconfirmed",
    ],
)
def test_each_known_alert_kind_has_its_own_template(kind):
    message = render(alert_row(kind, {"detail": "fixture-detail-value"}))
    generic = render(alert_row("zzz_unknown_kind", {"detail": "fixture-detail-value"}))
    assert kind in message["Subject"]
    assert "fixture-detail-value" in message.get_content()
    # A named template says more than the generic one does.
    body = message.get_content()
    generic_body = generic.get_content()
    assert body.replace(kind, "K") != generic_body.replace("zzz_unknown_kind", "K")


def test_unknown_alert_kind_uses_generic_template():
    body = body_of(alert_row("something_new", {"detail": "x"}))
    assert "something_new" in body and "detail: x" in body


def test_boundary_reminder_says_paid_calls_charge_current_cycle():
    body = body_of(alert_row("cycle_boundary_unconfirmed", BOUNDARY_PAYLOAD))
    assert (
        "Paid calls keep charging the current cycle until you confirm the new end with "
        "tars confirm-cycle-end"
    ) in body
    assert "2031-03-02" in body and "2031-04-05" in body  # charging cycle
    assert "2031-05-05" in body  # proposed cycle


def test_generic_template_redacts_payload_values():
    secret = "sk-ant-api03-" + "A" * 40
    body = body_of(alert_row("something_new", {"detail": f"key {secret} leaked"}))
    assert secret not in body


# Event text is data -------------------------------------------------------------------------


MIME_HEADERS = {"content-type", "content-transfer-encoding", "mime-version"}


def header_names(message) -> list[str]:
    """The headers the renderer set itself, apart from the ones that describe the body."""
    return [name for name, _ in message.items() if name.lower() not in MIME_HEADERS]


@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r", " ", "\x85", "\x00"])
def test_a_line_break_in_an_alert_kind_cannot_create_a_header(newline):
    evil = f"gap{newline}Bcc: attacker@example.invalid"
    message = render(alert_row(evil, {"detail": "x"}))
    assert header_names(message) == ["Subject"]
    assert not any(c in message["Subject"] for c in "\r\n \x85\x00")
    assert "Bcc" not in message  # not a header


def test_a_line_break_in_the_stored_row_kind_cannot_create_a_header():
    row = NotificationRow(id=uuid4(), kind="alert:a\r\nTo: x@example.invalid", payload={})
    message = render(row)
    assert header_names(message) == ["Subject"]


def test_a_line_break_in_a_payload_value_cannot_forge_a_body_line():
    forged = "x\nSpend to date: $0.01\r\nProjected exhaustion: never"
    body = body_of(alert_row("something_new", {"detail": forged}))
    lines = body.splitlines()
    assert not any(line.startswith("Spend to date") for line in lines)
    assert not any(line.startswith("Projected exhaustion") for line in lines)
    assert any(line.startswith("detail: x") for line in lines)


def test_a_line_break_in_a_payload_key_cannot_forge_a_body_line():
    body = body_of(alert_row("something_new", {"a\nForged: yes": "v"}))
    assert not any(line.startswith("Forged") for line in body.splitlines())


def test_a_line_break_in_threshold_payload_text_stays_on_one_line():
    body = body_of(threshold_row(by_line={"reserve\nSpend to date: $0": "1"}))
    assert not any(line.startswith("Spend to date: $0") for line in body.splitlines())


def test_markup_and_format_strings_are_shown_literally():
    text = "<script>alert(1)</script> {0} %s ${HOME} <b>bold</b>"
    message = render(alert_row("something_new", {"detail": text}))
    assert message.get_content_type() == "text/plain"
    assert f"detail: {text}" in message.get_content()


def test_a_very_long_value_is_cut():
    body = body_of(alert_row("something_new", {"detail": "a" * 100_000}))
    assert len(body) < 5_000


def test_a_very_long_alert_kind_keeps_the_subject_short():
    assert len(render(alert_row("k" * 10_000))["Subject"]) < 200


def test_nested_and_non_text_values_are_rendered_without_error():
    body = body_of(alert_row("something_new", {"n": 3, "d": {"a": [1, 2]}, "none": None}))
    assert "n: 3" in body and ("none: None" in body or "none: null" in body)


def test_the_payload_is_not_changed_by_rendering():
    row = alert_row("something_new", {"detail": "a\nb"})
    render(row)
    assert row.payload["detail"] == "a\nb"


def test_a_missing_cycle_confirmed_counts_as_not_confirmed():
    payload = {k: v for k, v in THRESHOLD_PAYLOAD.items() if k != "cycle_confirmed"}
    row = NotificationRow(
        id=uuid4(), kind="credit_threshold", threshold=Decimal("0.5"), payload=payload
    )
    assert "Cycle end not yet confirmed by the owner" in body_of(row)


def test_budget_lines_follow_the_configured_order_then_sorted_names():
    row = threshold_row(by_line={"b_extra": "1", "reserve": "2", "trader": "3", "a_extra": "4"})
    lines = [
        x.strip() for x in render(row, line_order=["trader", "reserve"]).get_content().splitlines()
    ]
    shown = [x.split(":")[0] for x in lines if x.endswith(tuple("0123456789")) and ": $" in x]
    names = [n for n in shown if n in {"b_extra", "reserve", "trader", "a_extra"}]
    assert names == ["trader", "reserve", "a_extra", "b_extra"]


def test_without_a_configured_order_lines_are_sorted_by_name():
    row = threshold_row(by_line={"trader": "3", "autopilot_live": "1", "reserve": "2"})
    body = body_of(row)
    assert body.index("autopilot_live") < body.index("reserve") < body.index("trader")


def test_a_huge_nested_value_is_cut_with_a_visible_marker():
    deep: object = "leaf"
    for _ in range(200):
        deep = {"k": deep}
    body = body_of(alert_row("something_new", {"big": list(range(1_000_000)), "deep": deep}))
    assert "[truncated]" in body and len(body) < 5_000


def test_too_many_fields_are_cut_with_a_visible_marker():
    payload = {f"field_{i:03d}": "v" for i in range(200)}
    body = body_of(alert_row("something_new", payload))
    assert "truncated" in body and "field_199" not in body


def test_a_long_value_ends_with_the_marker():
    body = body_of(alert_row("something_new", {"detail": "a" * 1_000}))
    assert "[truncated]" in body


def test_the_work_before_redaction_is_bounded_by_the_caps_not_the_payload(monkeypatch):
    from tars.notifier import render as render_module

    walked: list[int] = []
    real = render_module.redact_obj

    def count(obj):
        def nodes(value) -> int:
            if isinstance(value, dict):
                return 1 + sum(nodes(k) + nodes(v) for k, v in value.items())
            if isinstance(value, list | tuple):
                return 1 + sum(nodes(v) for v in value)
            return 1

        walked.append(nodes(obj))
        return real(obj)

    monkeypatch.setattr(render_module, "redact_obj", count)
    deep: object = "leaf"
    for _ in range(300):
        deep = {"k": deep}
    payload = {f"f{i}": "x" * 100_000 for i in range(100)}
    payload |= {"big": list(range(1_000_000)), "deep": deep}
    body = body_of(alert_row("something_new", payload))
    assert "truncated" in body
    assert walked and max(walked) < 5_000
    assert sum(len(str(v)) for v in payload.values() if isinstance(v, str)) > 5_000_000


# Bounding must never leave a secret partly visible ---------------------------------------

FAKE_KEY = "sk-ant-api03-Zq7Kp2Xw9Lm4Nv8Rt3Yb6Hc1Gd5Fs0JaEuIoPQ"


def leaked(body: str, secret: str = FAKE_KEY, size: int = 6) -> list[str]:
    """Every piece of the secret, `size` characters long, that appears in the body."""
    return [
        secret[i : i + size] for i in range(len(secret) - size + 1) if secret[i : i + size] in body
    ]


OFFSETS = [0, 100, 250, 280, 295, 300, 305, 400, 540, 560, 580, 590, 595, 599, 600, 601, 700, 1500]


@pytest.mark.parametrize("offset", OFFSETS)
def test_a_key_straddling_a_cut_in_a_plain_string_is_never_partly_shown(offset):
    detail = "x" * offset + FAKE_KEY + "y" * 50
    body = body_of(alert_row("something_new", {"detail": detail}))
    assert leaked(body) == []


@pytest.mark.parametrize("offset", OFFSETS)
def test_a_key_straddling_a_cut_in_a_json_looking_string_is_never_partly_shown(offset):
    detail = json.dumps({"note": "x" * offset + FAKE_KEY + "y" * 50, "n": 1})
    body = body_of(alert_row("something_new", {"detail": detail}))
    assert leaked(body) == []


@pytest.mark.parametrize("offset", [0, 590, 1190, 1950])
def test_a_key_in_a_nested_value_is_never_partly_shown(offset):
    detail = {"inner": ["x" * offset + FAKE_KEY]}
    assert leaked(body_of(alert_row("something_new", {"detail": detail}))) == []


def test_a_value_over_the_hard_limit_is_replaced_whole_by_a_marker():
    body = body_of(alert_row("something_new", {"detail": "x" * 50_000 + FAKE_KEY}))
    assert "[value too long, omitted: 50051 characters]" in body
    assert leaked(body) == []


def test_a_key_name_whose_secret_word_is_beyond_sixty_characters_still_hides_its_value():
    name = "a" * 70 + "_password"
    body = body_of(alert_row("something_new", {name: "hunter2-FAKE-value"}))
    assert "hunter2-FAKE-value" not in body


def test_a_key_name_over_the_hard_limit_hides_its_value_and_is_not_shown():
    name = "b" * 500 + "_note"
    body = body_of(alert_row("something_new", {name: "visible-or-not-FAKE"}))
    assert "visible-or-not-FAKE" not in body and "bbbbbbbbbb" not in body
    assert "[key too long" in body


def test_a_long_secret_key_name_in_a_nested_mapping_hides_its_value():
    name = "c" * 90 + "_api_key"
    body = body_of(alert_row("something_new", {"detail": {name: "nested-FAKE-secret"}}))
    assert "nested-FAKE-secret" not in body


def test_the_characters_handed_to_redaction_are_bounded():
    from tars.notifier import render as render_module

    seen: list[int] = []
    real = render_module.redact_obj

    def count(obj):
        def chars(value) -> int:
            if isinstance(value, dict):
                return sum(chars(k) + chars(v) for k, v in value.items())
            if isinstance(value, list | tuple):
                return sum(chars(v) for v in value)
            return len(value) if isinstance(value, str) else 0

        seen.append(chars(obj))
        return real(obj)

    import pytest as _pytest

    with _pytest.MonkeyPatch.context() as patch:
        patch.setattr(render_module, "redact_obj", count)
        payload = {f"f{i}": ["z" * 1_900] * 20 for i in range(60)}
        body_of(alert_row("something_new", payload))
    assert seen and max(seen) <= 25_000


# Fix round: nothing silently dropped, every shown text redacted whole ----------------------


def test_thirty_top_level_fields_are_all_shown():
    payload = {f"f{i:02d}": "v" for i in range(30)}
    body = body_of(alert_row("something_new", payload))
    assert all(f"f{i:02d}: v" in body for i in range(30))


def test_a_container_over_the_item_limit_leaves_a_marker_and_keeps_exactly_the_limit():
    body = body_of(alert_row("something_new", {"items": list(range(25))}))
    assert "19" in body and "20" not in body.replace("20,", "")  # 20 items: 0..19
    assert "[truncated]" in body
    exact = body_of(alert_row("something_new", {"items": list(range(20))}))
    assert "[truncated]" not in exact


def test_a_dict_over_the_item_limit_leaves_a_marker():
    body = body_of(alert_row("something_new", {"d": {f"k{i:02d}": i for i in range(25)}}))
    assert "[truncated]" in body and "k24" not in body


def test_an_exhausted_character_budget_by_keys_stops_the_container_with_a_marker():
    wide = {f"{'k' * 190}{i:03d}": 1 for i in range(20)}
    payload = {f"g{i}": dict(wide) for i in range(12)}
    body = body_of(alert_row("something_new", payload))
    assert "[truncated]" in body
    assert len(body) < 60_000


@pytest.mark.parametrize("field", ["cycle_end", "cycle_start", "projected_exhaustion"])
def test_a_key_in_a_credit_date_field_is_never_partly_shown(field):
    body = body_of(threshold_row(0.75, **{field: FAKE_KEY}))
    assert leaked(body, size=16) == []


def test_a_key_as_a_budget_line_name_is_never_partly_shown():
    row = threshold_row(0.75, by_line={FAKE_KEY: "1.00"})
    assert leaked(body_of(row), size=16) == []


def test_a_key_in_the_credit_subject_cycle_start_is_never_partly_shown():
    row = threshold_row(0.75, cycle_start=FAKE_KEY)
    row = NotificationRow(
        id=row.id, kind=row.kind, threshold=row.threshold, cycle_start=None, payload=row.payload
    )
    assert leaked(render(row)["Subject"], size=16) == []


@pytest.mark.parametrize(
    "field", ["charging_start", "charging_end", "proposed_start", "proposed_end"]
)
def test_a_key_in_a_boundary_date_field_is_never_partly_shown(field):
    payload = {**BOUNDARY_PAYLOAD, field: FAKE_KEY}
    assert leaked(body_of(alert_row("cycle_boundary_unconfirmed", payload)), size=16) == []


def test_a_key_as_an_alert_kind_is_never_partly_shown_in_subject_or_body():
    message = render(alert_row(FAKE_KEY, {"a": 1}))
    assert leaked(message["Subject"], size=16) == []
    assert leaked(message.get_content(), size=16) == []


def test_ten_megabytes_of_bytes_return_quickly_with_a_marker():
    import time

    start = time.monotonic()
    body = body_of(alert_row("something_new", {"blob": b"A" * 10_000_000}))
    assert time.monotonic() - start < 2
    assert "omitted" in body or "[truncated]" in body
    assert len(body) < 5_000


def test_a_set_and_other_objects_are_shown_as_text_not_passed_whole():
    class Odd:
        def __str__(self) -> str:
            return "odd-" + FAKE_KEY

    body = body_of(alert_row("something_new", {"s": {1, 2}, "o": Odd(), "t": frozenset({"x"})}))
    assert leaked(body, size=16) == []
    assert "1" in body and "x" in body


def _bounded_for_test(value):
    from tars.notifier.render import MAX_REDACT_CHARS, MAX_REDACT_NODES, _bounded

    return _bounded(value, [MAX_REDACT_NODES, MAX_REDACT_CHARS])


def test_bounded_keeps_exactly_the_item_limit_and_marks_the_cut():
    from tars.notifier.render import MAX_ITEMS, TRUNCATED

    out = _bounded_for_test({"l": list(range(MAX_ITEMS + 5)), "d": {i: 1 for i in range(30)}})
    assert out["l"][:MAX_ITEMS] == list(range(MAX_ITEMS)) and out["l"][MAX_ITEMS] == TRUNCATED
    assert len(out["l"]) == MAX_ITEMS + 1
    assert TRUNCATED in out["d"] and len(out["d"]) == MAX_ITEMS + 1
    assert _bounded_for_test({"l": list(range(MAX_ITEMS))})["l"] == list(range(MAX_ITEMS))


def test_bounded_stops_a_container_once_the_character_budget_is_spent_by_keys():
    from tars.notifier.render import MAX_REDACT_CHARS, MAX_REDACT_NODES, TRUNCATED, _bounded

    wide = {f"{'k' * 150}{i:03d}": 1 for i in range(20)}
    out = _bounded(wide, [MAX_REDACT_NODES, 500])
    assert TRUNCATED in out and len(out) < 20
    assert MAX_REDACT_CHARS > 500


def test_bounded_turns_bytes_sets_and_objects_into_text_before_redaction():
    out = _bounded_for_test({"b": b"abc", "s": {1}, "o": object(), "big": b"A" * 10_000_000})
    assert isinstance(out["b"], str) and out["s"] == [1] and isinstance(out["o"], str)
    assert out["big"].startswith("[value too long, omitted")
