"""Turning a notification row into a plain-text email.

Everything that comes from an event (alert kinds, payload keys and values) is data. It is
cut to one short line of printable text before it is shown, so it can neither add a mail
header nor forge a line of the message. Subjects are built from fixed words and a kind that
has been reduced to a safe alphabet. Money and dates are formatted here from the payload.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from email.message import EmailMessage
from typing import Any

from tars.core.models import NotificationRow
from tars.core.redaction import redact_obj

MAX_VALUE_CHARS = 300
MAX_KIND_CHARS = 64
MAX_FIELDS = 40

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


def one_line(value: object, limit: int = MAX_VALUE_CHARS) -> str:
    """Text safe to place in a single line: control and separator characters become spaces,
    runs of spaces collapse, and the result is cut to `limit` characters."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, dict | list | tuple):
        text = json.dumps(value, ensure_ascii=True, default=str, sort_keys=True)
    else:
        text = str(value)
    cleaned = "".join(
        " " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in text
    )
    cleaned = " ".join(cleaned.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def safe_kind(kind: object) -> str:
    """A kind reduced to letters, digits and `_.-`, for use in a subject or a stored name."""
    text = kind if isinstance(kind, str) else "unknown"
    return _UNSAFE_KIND.sub("_", text)[:MAX_KIND_CHARS] or "unknown"


def _usd(value: object) -> str:
    return f"${Decimal(str(value)).quantize(_CENT, rounding=ROUND_HALF_UP):f}"


def _day(value: object) -> str:
    try:
        return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d")
    except ValueError:
        return one_line(value, 40)


def _percent(threshold: Decimal) -> str:
    return f"{(threshold * 100).normalize():f}"


def _message(subject: str, lines: list[str]) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = subject
    message.set_content("\n".join(lines) + "\n")
    return message


def _render_credit(row: NotificationRow) -> EmailMessage:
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
    if not payload.get("cycle_confirmed", True):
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
    for line, usd in payload["by_line"].items():
        lines.append(f"  {one_line(line, 60)}: {_usd(usd)}")
    subject = f"TARS credit at {_percent(threshold)}% for cycle starting {cycle_start}"
    return _message(subject, lines)


def _fields(payload: dict[str, Any], skip: tuple[str, ...] = ("kind",)) -> list[str]:
    shown = redact_obj({k: v for k, v in payload.items() if k not in skip})
    lines = [f"{one_line(k, 60)}: {one_line(v)}" for k, v in list(shown.items())[:MAX_FIELDS]]
    if len(shown) > MAX_FIELDS:
        lines.append(f"... and {len(shown) - MAX_FIELDS} more fields")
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
    name = safe_kind(kind)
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


def render(notification: NotificationRow) -> EmailMessage:
    """The email for one notification row. Raises if the payload lacks what its kind needs."""
    kind = notification.kind
    if kind == "credit_threshold":
        return _render_credit(notification)
    if kind.startswith("alert:"):
        return _render_alert(notification, kind.removeprefix("alert:"))
    return _render_alert(notification, kind)
