"""Billing cycle arithmetic.

Every boundary is 00:00 UTC. The first cycle's end comes from server configuration; the
next cycle is only proposed here (the database function `tars_ensure_cycle_at` makes the
same proposal) until the owner confirms it. Every timestamp must be timezone-aware.
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta


class CycleConfigError(ValueError):
    """Cycle configuration or a timestamp given to a cycle function is invalid."""


def _aware(t: datetime, what: str) -> datetime:
    if t.tzinfo is None or t.utcoffset() is None:
        raise CycleConfigError(f"{what} must be timezone-aware")
    return t


def _midnight_utc(t: datetime, what: str) -> datetime:
    utc = _aware(t, what).astimezone(UTC)
    if utc.timetz().replace(tzinfo=None) != time(0):
        raise CycleConfigError(f"{what} must be exactly 00:00 UTC")
    return utc


def _check_day(day: int) -> int:
    if isinstance(day, bool) or not isinstance(day, int) or not 1 <= day <= 31:
        raise CycleConfigError("cycle start day must be 1..31")
    return day


@dataclass(frozen=True)
class CycleBounds:
    start: datetime
    end: datetime
    confirmed: bool

    def __post_init__(self) -> None:
        start = _midnight_utc(self.start, "cycle start")
        end = _midnight_utc(self.end, "cycle end")
        if end <= start:
            raise CycleConfigError("cycle end must be after its start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def contains(self, t: datetime) -> bool:
        """Start inclusive, end exclusive."""
        return self.start <= _aware(t, "timestamp") < self.end

    @property
    def length(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class CycleConfig:
    start_at: datetime
    end_at: datetime
    start_day: int

    def __post_init__(self) -> None:
        start = _midnight_utc(self.start_at, "cycle start")
        end = _midnight_utc(self.end_at, "cycle end")
        if end <= start:
            raise CycleConfigError("cycle end must be after its start")
        _check_day(self.start_day)

    def current_bounds(self) -> CycleBounds:
        return CycleBounds(self.start_at, self.end_at, confirmed=True)


def _parse_time(env: Mapping[str, str], key: str) -> datetime:
    text = env.get(key, "").strip()
    if not text:
        raise CycleConfigError(f"{key} is not set")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise CycleConfigError(f"{key} is not an ISO 8601 timestamp") from None


def _to_utc(t: datetime) -> datetime:
    """The same instant in UTC; a naive value is left for CycleConfig to refuse."""
    return t.astimezone(UTC) if t.tzinfo is not None else t


def load_cycle_config(env: Mapping[str, str]) -> CycleConfig:
    start = _parse_time(env, "TARS_CYCLE_START_AT")
    end = _parse_time(env, "TARS_CYCLE_END_AT")
    try:
        day = int(env.get("TARS_CYCLE_START_DAY", "").strip())
    except ValueError:
        raise CycleConfigError("TARS_CYCLE_START_DAY must be a whole number") from None
    return CycleConfig(_to_utc(start), _to_utc(end), day)


def propose_next_cycle(prev_end: datetime, start_day: int) -> CycleBounds:
    """The unconfirmed cycle that follows one ending at `prev_end`.

    It ends at the earliest 00:00 UTC strictly after `prev_end` on day `start_day`,
    or the last day of a month that is too short.
    """
    start = _midnight_utc(prev_end, "previous cycle end")
    _check_day(start_day)
    year, month = start.year, start.month
    for _ in range(3):
        day = min(start_day, calendar.monthrange(year, month)[1])
        candidate = datetime(year, month, day, tzinfo=UTC)
        if candidate > start:
            return CycleBounds(start, candidate, confirmed=False)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    raise AssertionError("a later month always has a later day")  # pragma: no cover
