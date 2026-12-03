"""Turning a notification row into a plain-text email.

Everything that comes from an event (alert kinds, payload keys and values) is data. It is
cut to one short line of printable text before it is shown, so it can neither add a mail
header nor forge a line of the message. Subjects are built from fixed words and a kind that
has been reduced to a safe alphabet. Money and dates are formatted here from the payload.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from email.message import EmailMessage
from itertools import islice
from typing import Any

from tars.core.models import NotificationRow
from tars.core.redaction import redact_obj

MAX_VALUE_CHARS = 300
MAX_KIND_CHARS = 64
MAX_FIELDS = 40
MAX_DEPTH = 4
MAX_ITEMS = 20
# What may be handed to redaction (see `_bounded`): a value or key longer than these is
# never cut and shown in part; it is withheld whole.
MAX_REDACT_STRING = 2_000
MAX_REDACT_KEY = 200
MAX_REDACT_NODES = 500
MAX_REDACT_CHARS = 20_000
TRUNCATED = "[truncated]"

_CENT = Decimal("0.01")
_UNSAFE_KIND = re.compile(r"[^A-Za-z0-9_.-]")

CONFIRM_SENTENCE = (
    "Paid calls keep charging the current cycle until you confirm the new end with "
    "tars confirm-cycle-end"
)

# What each alert kind means, in a sentence. The payload fields follow in the body.
ALERT_HEADLINES: dict[str, str] = {
    "reconciliation_gap": (
        "The cost ledger and the provider's own daily figures differ by more than the "
        "accepted margin. The higher figure governs budget decisions."
    ),
    "orphaned_reservation": (
        "A budget reservation was never settled by its caller and has been released."
    ),
    "provider_budget_exhausted": (
        "The provider refused a call because a spend limit or the credit is used up. "
        "Paid calls stop until you act."
    ),
    "provider_key_rejected": "The provider rejected an API key. Paid calls cannot be made.",
    "reconciliation_unavailable": (
        "The ledger cannot be checked against the provider's figures at the moment."
    ),
    "spend_outside_tars_workspace": (
        "The provider shows spend in the organisation that is not in the TARS workspace."
    ),
    "backup_copy_failed": "Copying the backup off the machine failed.",
    "cycle_boundary_unconfirmed": (
        "The billing cycle has ended and the next one is not confirmed yet."
    ),
}


class _Enough(Exception):
    """Raised once a value has produced more text than will be shown."""


def _flatten(value: object, out: list[str], size: list[int], limit: int, depth: int = 0) -> None:
    """Compact text for a value, stopping early on depth, item count and total length, so
    the work done is bounded however large the value is."""

    def add(piece: str) -> None:
        out.append(piece)
        size[0] += len(piece)
        if size[0] > limit:
            raise _Enough

    if isinstance(value, dict | list | tuple):
        if depth >= MAX_DEPTH:
            add(TRUNCATED)
            return
        pairs = value.items() if isinstance(value, dict) else enumerate(value)
        add("{" if isinstance(value, dict) else "[")
        for count, (key, item) in enumerate(pairs):
            if count >= MAX_ITEMS:
                add(f", {TRUNCATED}")
                break
            if count:
                add(", ")
            if isinstance(value, dict):
                add(f"{str(key)[:60]}: ")
            _flatten(item, out, size, limit, depth + 1)
        add("}" if isinstance(value, dict) else "]")
    else:
        add(str(value)[: limit + 1])


def one_line(value: object, limit: int = MAX_VALUE_CHARS) -> str:
    """Text safe to place in a single line: control and separator characters become spaces,
    runs of spaces collapse, and the result is cut to `limit` characters with a visible
    marker. The work done is bounded by the limit, not by the size of the value."""
    cut = False
    if isinstance(value, str):
        text = value[: limit * 4]
        cut = len(text) < len(value)
    else:
        parts: list[str] = []
        try:
            _flatten(value, parts, [0], limit)
        except _Enough:
            cut = True
        text = "".join(parts)
    cleaned = "".join(
        " " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in text
    )
    cleaned = " ".join(cleaned.split())
    if cut or len(cleaned) > limit:
        keep = max(limit - len(TRUNCATED) - 1, 0)
        return f"{cleaned[:keep]} {TRUNCATED}"
    return cleaned


def safe_kind(kind: object) -> str:
    """A kind reduced to letters, digits and `_.-`, for use in a subject or a stored name."""
    text = kind if isinstance(kind, str) else "unknown"
    return _UNSAFE_KIND.sub("_", text)[:MAX_KIND_CHARS] or "unknown"


def _usd(value: object) -> str:
    return f"${Decimal(str(value)).quantize(_CENT, rounding=ROUND_HALF_UP):f}"


def _day(value: object) -> str:
    if isinstance(value, str) and len(value) <= MAX_REDACT_STRING:
        try:
            return datetime.fromisoformat(value).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return _text(value, 40)


def _percent(threshold: Decimal) -> str:
    return f"{(threshold * 100).normalize():f}"


def _message(subject: str, lines: list[str]) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = subject
    message.set_content("\n".join(lines) + "\n")
    return message


def _ordered_lines(by_line: dict[str, Any], line_order: Sequence[str]) -> list[tuple[str, Any]]:
    """Budget lines in the configured order, then any others by name."""
    rank = {name: i for i, name in enumerate(line_order)}
    return sorted(by_line.items(), key=lambda item: (rank.get(item[0], len(rank)), item[0]))


def _render_credit(row: NotificationRow, line_order: Sequence[str]) -> EmailMessage:
    payload = row.payload
    threshold = row.threshold if row.threshold is not None else Decimal(str(payload["threshold"]))
    cycle_start = row.cycle_start.strftime("%Y-%m-%d") if row.cycle_start else None
    cycle_start = cycle_start or _day(payload["cycle_start"])
    projected = payload.get("projected_exhaustion")
    lines = [
        f"Spend has reached {_percent(threshold)}% of this cycle's credit.",
        "",
        f"Cycle: {cycle_start} to {_day(payload['cycle_end'])}",
    ]
    if payload.get("cycle_confirmed") is not True:
        lines.append("Cycle end not yet confirmed by the owner")
    lines += [
        f"Spend to date: {_usd(payload['spend_usd'])}",
        f"Credit: {_usd(payload['credit_usd'])}",
        f"Daily burn: {_usd(payload['daily_burn_usd'])}",
        "Projected exhaustion: "
        + ("not before the cycle ends" if projected is None else _day(projected)),
        f"Cycle end: {_day(payload['cycle_end'])}",
        "",
        "Spend by budget line:",
    ]
    for line, usd in _ordered_lines(payload["by_line"], line_order):
        lines.append(f"  {_text(line, 60)}: {_usd(usd)}")
    subject = f"TARS credit at {_percent(threshold)}% for cycle starting {cycle_start}"
    return _message(subject, lines)


def _bounded(value: object, budget: list[int], depth: int = 0, limit: int = MAX_ITEMS) -> object:
    """A copy of the value to hand to redaction, with the structure bounded and no value split.

    The structure is cut before redaction (depth, items per container, and a total of
    `MAX_REDACT_NODES` values and `MAX_REDACT_CHARS` characters), and every cut leaves a
    visible marker: a container with more than `limit` items keeps `limit` of them and then
    a marker, and one that runs out of budget stops with a marker. A string is never cut: it
    is passed whole when it is at most `MAX_REDACT_STRING` characters, so the redactor sees
    every credential in full, and above that it is replaced entirely by a marker. A key is
    passed whole when it is at most `MAX_REDACT_KEY` characters (the redactor decides from
    the whole name whether the value under it is a secret); a longer key is not shown, and
    the value under it is withheld. Anything that is not text, a number, a boolean, None, a
    mapping or a list is turned into text first (a set is treated as a list). Only after
    redaction is anything shortened for display, and then only the redacted text.
    """
    budget[0] -= 1
    if budget[0] < 0 or depth > MAX_DEPTH:
        return TRUNCATED
    if isinstance(value, set | frozenset):
        value = list(islice(value, limit + 1))
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for index, (key, item) in enumerate(islice(value.items(), limit + 1)):
            if index >= limit or budget[0] <= 0 or budget[1] <= 0:
                out[TRUNCATED] = "more items omitted"
                break
            name = str(key)
            if len(name) > MAX_REDACT_KEY:
                out[f"[key too long: {len(name)} characters]#{index}"] = "[REDACTED:key]"
            else:
                budget[1] -= len(name)
                out[name] = _bounded(item, budget, depth + 1)
        return out
    if isinstance(value, list | tuple):
        items: list[object] = []
        for index, item in enumerate(islice(value, limit + 1)):
            if index >= limit or budget[0] <= 0 or budget[1] <= 0:
                items.append(TRUNCATED)
                break
            items.append(_bounded(item, budget, depth + 1))
        return items
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, bytes | bytearray | memoryview) and len(value) > MAX_REDACT_STRING:
        return f"[value too long, omitted: {len(value)} bytes]"
    text = value if isinstance(value, str) else str(value)
    if len(text) > MAX_REDACT_STRING:
        return f"[value too long, omitted: {len(text)} characters]"
    budget[1] -= len(text)
    return text if budget[1] >= 0 else TRUNCATED


def _redacted_whole(value: object) -> object:
    """The value after redaction of the whole of it (never a fragment), within the caps."""
    return redact_obj(_bounded(value, [MAX_REDACT_NODES, MAX_REDACT_CHARS]))


def _text(value: object, limit: int = MAX_VALUE_CHARS) -> str:
    """Event text for a line of the email: redacted whole first, then shortened to show."""
    return one_line(_redacted_whole(value), limit)


def _fields(payload: dict[str, Any], skip: tuple[str, ...] = ("kind",)) -> list[str]:
    """`name: value` lines for the payload, redacted. The work done is bounded by the caps
    above, not by the size of the payload."""
    budget = [MAX_REDACT_NODES, MAX_REDACT_CHARS]
    bounded = _bounded(
        {k: v for k, v in islice(((k, payload[k]) for k in payload if k not in skip), MAX_FIELDS)},
        budget,
        limit=MAX_FIELDS,
    )
    shown = redact_obj(bounded)
    lines = [f"{one_line(k, 60)}: {one_line(v)}" for k, v in shown.items()]
    total = sum(1 for k in payload if k not in skip)
    if total > MAX_FIELDS:
        lines.append(f"... and {total - MAX_FIELDS} more fields ({TRUNCATED})")
    return lines


def _render_boundary(payload: dict[str, Any]) -> list[str]:
    return [
        f"Charging cycle: {_day(payload.get('charging_start'))} to "
        f"{_day(payload.get('charging_end'))}",
        f"Proposed cycle: {_day(payload.get('proposed_start'))} to "
        f"{_day(payload.get('proposed_end'))}",
        CONFIRM_SENTENCE,
    ]


_EXTRA: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "cycle_boundary_unconfirmed": _render_boundary,
}


def _render_alert(row: NotificationRow, kind: str) -> EmailMessage:
    payload = row.payload if isinstance(row.payload, dict) else {}
    name = safe_kind(_redacted_whole(kind))
    headline = ALERT_HEADLINES.get(kind)
    lines = [headline or "An alert was raised that has no message of its own.", ""]
    lines.append(f"Alert kind: {name}")
    if kind in _EXTRA:
        lines += _EXTRA[kind](payload)
    else:
        lines += _fields(payload)
    if kind in _EXTRA:
        lines += ["", *_fields(payload, skip=("kind", *_boundary_keys()))]
    return _message(f"TARS alert: {name}", lines)


def _boundary_keys() -> tuple[str, ...]:
    return ("charging_start", "charging_end", "proposed_start", "proposed_end")


def render(notification: NotificationRow, line_order: Sequence[str] = ()) -> EmailMessage:
    """The email for one notification row. Raises if the payload lacks what its kind needs."""
    kind = notification.kind
    if kind == "credit_threshold":
        return _render_credit(notification, line_order)
    if kind.startswith("alert:"):
        return _render_alert(notification, kind.removeprefix("alert:"))
    return _render_alert(notification, kind)
