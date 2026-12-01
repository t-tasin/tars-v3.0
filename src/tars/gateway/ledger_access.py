"""The gateway's use of the ledger: reserve, release and settle, with every failure typed.

A reservation made while its caller is cancelled is released as soon as it exists, a release
or settlement that fails is logged by error type and leaves the reservation open (still
counted), and nothing the ledger or the database raises reaches the caller untyped.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal

from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeout

from tars.core.errors import describe_error
from tars.core.logging import get_logger
from tars.gateway import errors as gerr
from tars.gateway.context import CallContext, Tasks
from tars.ledger.errors import (
    BudgetExhausted,
    CycleChanged,
    HardStopReached,
    InvalidAmount,
    LedgerError,
    NoCurrentCycle,
    RunIdRequired,
)
from tars.ledger.reservations import Ledger, Reservation

log = get_logger(__name__)

RETRYABLE_SQLSTATES = frozenset({"40P01", "40001"})  # deadlock, serialization failure
SETTLE_ATTEMPTS = 3


def sqlstate(exc: DBAPIError) -> str | None:
    orig = exc.orig
    for candidate in (orig, getattr(orig, "__cause__", None)):
        code = getattr(candidate, "sqlstate", None)
        if isinstance(code, str):
            return code
    return None


@contextmanager
def ledger_errors() -> Iterator[None]:
    """Turn what the ledger and the database raise into typed gateway errors. The ledger's
    budget refusals are typed already and pass through."""
    try:
        yield
    except (BudgetExhausted, HardStopReached, NoCurrentCycle, RunIdRequired):
        raise
    except CycleChanged:
        raise gerr.LedgerBusy from None
    except InvalidAmount:
        raise gerr.InvalidRequest("invalid_amount") from None
    except LedgerError:
        raise gerr.GatewayInternalError from None
    except gerr.GatewayError:
        raise
    except DBAPIError as exc:
        if sqlstate(exc) in RETRYABLE_SQLSTATES:
            raise gerr.LedgerBusy from None
        raise gerr.LedgerUnavailable from None
    except (SQLAlchemyTimeout, TimeoutError):  # no connection from the pool in time
        raise gerr.LedgerBusy from None
    except (SQLAlchemyError, OSError):
        raise gerr.LedgerUnavailable from None
    except Exception:  # whatever else the ledger raised: never raw
        raise gerr.GatewayInternalError from None


class LedgerAccess:
    def __init__(self, ledger: Ledger, tasks: Tasks) -> None:
        self._ledger = ledger
        self._tasks = tasks

    async def reserve(self, c: CallContext, worst: Decimal) -> Reservation:
        """Reserve; if the caller is cancelled meanwhile, the reservation that may still
        commit is released as soon as it exists, because nobody would hold its id."""

        async def go() -> Reservation:
            with ledger_errors():
                return await self._ledger.reserve(
                    purpose=c.purpose, run_id=c.run_id, amount_usd=worst
                )

        task = self._tasks.spawn(go())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._release_late)
            raise

    def _release_late(self, task: asyncio.Task[Reservation]) -> None:
        if task.cancelled() or task.exception() is not None:
            return
        self._tasks.spawn(self.release(task.result()))

    async def release(self, reservation: Reservation) -> None:
        try:
            await self._ledger.release(reservation.id)
        except Exception as exc:  # it then stays open and the orphan sweep finds it
            log.error(
                "gateway.release_failed", reservation=str(reservation.id), error=describe_error(exc)
            )

    async def release_shielded(self, reservation: Reservation) -> None:
        """Release as a tracked task that the caller's cancellation does not interrupt."""
        await asyncio.shield(self._tasks.spawn(self.release(reservation)))

    async def settle(self, reservation: Reservation, usd: Decimal) -> None:
        """Settle at the exact cost. The money is spent, so a failure here never fails the
        call: the reservation stays open (still counted at its larger amount) and is logged."""
        for attempt in range(SETTLE_ATTEMPTS):
            try:
                await asyncio.shield(self._ledger.settle(reservation.id, usd))
                return
            except DBAPIError as exc:
                if sqlstate(exc) in RETRYABLE_SQLSTATES and attempt + 1 < SETTLE_ATTEMPTS:
                    continue
                error = describe_error(exc)
            except Exception as exc:
                error = describe_error(exc)
            log.error("gateway.settle_failed", reservation=str(reservation.id), error=error)
            return
