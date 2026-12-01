"""Why the ledger refused a reservation or a state change.

Messages carry identifiers and amounts only, never text from outside.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID


class LedgerError(Exception):
    """Base of every ledger refusal."""


class InvalidAmount(LedgerError, ValueError):
    """An amount that is not a finite `Decimal`, is negative (or zero where money must be
    reserved), or does not fit the database's NUMERIC(14,6) column."""


class RunIdRequired(LedgerError):
    """The purpose's agent has a per-run cap, so every reservation must name its run."""

    def __init__(self, purpose: str) -> None:
        super().__init__(f"purpose {purpose} is run-capped and needs a run id")
        self.purpose = purpose


class BudgetExhausted(LedgerError):
    """A line, run or day limit would be exceeded by the reservation."""

    def __init__(
        self,
        scope: Literal["line", "run", "day"],
        name: str,
        needed_usd: Decimal,
        available_usd: Decimal,
    ) -> None:
        super().__init__(f"{scope} {name}: needed {needed_usd}, available {available_usd}")
        self.scope = scope
        self.name = name
        self.needed_usd = needed_usd
        self.available_usd = available_usd


class HardStopReached(LedgerError):
    """Effective spend plus the reservation would pass the cycle's hard stop."""

    def __init__(
        self, cycle_start: datetime, effective_usd: Decimal, hard_stop_usd: Decimal
    ) -> None:
        super().__init__(
            f"cycle {cycle_start.isoformat()}: effective {effective_usd}, hard stop {hard_stop_usd}"
        )
        self.cycle_start = cycle_start
        self.effective_usd = effective_usd
        self.hard_stop_usd = hard_stop_usd


class NoCurrentCycle(LedgerError):
    """No cycle is seeded (or no budget configuration exists): every paid call is refused."""

    def __init__(self) -> None:
        super().__init__("no current budget cycle")


class ReservationNotOpen(LedgerError):
    """The reservation does not exist or was already settled or released."""

    def __init__(self, reservation_id: UUID) -> None:
        super().__init__(f"reservation {reservation_id} is not open")
        self.reservation_id = reservation_id


class CycleChanged(LedgerError):
    """The set of cycles to check kept changing while the reservation was being made; the
    reservation was not made and the caller should try again."""

    def __init__(self) -> None:
        super().__init__("the current budget cycle changed during the reservation; retry")


class CallIdConflict(LedgerError):
    """A call was recorded under an identifier that already holds a different call."""

    def __init__(self, call_id: UUID) -> None:
        super().__init__(f"call {call_id} is already recorded with different values")
        self.call_id = call_id
