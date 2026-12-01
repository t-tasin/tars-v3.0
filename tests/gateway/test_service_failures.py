"""What a failure leaves behind: the reservation, the row, the error the caller sees."""

import asyncio
from decimal import Decimal
from types import SimpleNamespace

import asyncpg
import pytest
from sqlalchemy.exc import DBAPIError, InvalidRequestError
from sqlalchemy.exc import TimeoutError as SATimeout

from tars.core.events_query import events_after
from tars.gateway.errors import (
    GatewayInternalError,
    LedgerBusy,
    LedgerUnavailable,
    ProviderError,
    RunIdRequired,
)
from tars.gateway.providers.base import ProviderResult
from tars.ledger.errors import CycleChanged
from tars.ledger.spend import cycle_spend
from tests.gateway.helpers import (
    TRIAGE_SCHEMA,
    all_calls,
    open_reservations,
    req,
    reservations,
    result,
)
from tests.ledger.helpers import FIRST_START

D = Decimal


class Blocking:
    """A provider whose call starts and then never finishes."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def complete(self, preq):
        self.started.set()
        await asyncio.Event().wait()

    async def embed(self, model, texts):
        raise AssertionError("not used")

    async def count_tokens(self, preq):
        raise AssertionError("not used")


class LedgerProxy:
    """The real ledger, with chosen operations failing or waiting."""

    def __init__(
        self, inner, *, reserve=None, settle=None, gate=None, release=None, release_gate=None
    ) -> None:
        self._inner = inner
        self.reserve_error = reserve
        self.settle_error = settle
        self.release_error = release
        self.release_gate = release_gate
        self.gate = gate
        self.entered = asyncio.Event()
        self.reserve_calls = 0

    @property
    def budget(self):
        return self._inner.budget

    async def reserve(self, **kw):
        self.reserve_calls += 1
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.reserve_error is not None:
            raise self.reserve_error
        return await self._inner.reserve(**kw)

    async def settle(self, *a):
        if self.settle_error is not None:
            raise self.settle_error
        return await self._inner.settle(*a)

    async def release(self, *a):
        if self.release_gate is not None:
            await self.release_gate.wait()
        if self.release_error is not None:
            raise self.release_error
        return await self._inner.release(*a)


def dbapi(orig: BaseException) -> DBAPIError:
    return DBAPIError("statement", {}, orig)


class Wrapped(Exception):
    """Like SQLAlchemy's adapter: the driver's error is the cause, not the `orig` itself."""


def wrapped(cause: BaseException) -> Exception:
    outer = Wrapped("adapted")
    outer.__cause__ = cause
    return outer


async def test_provider_error_that_billed_nothing_releases_the_reservation(gw, fake, gw_db):
    fake.script = [ProviderError(retryable=True, not_billed=True)]
    with pytest.raises(ProviderError) as e:
        await gw.call(req(alias="fix-cheap"))
    assert e.value.retryable
    assert [r[1] for r in await reservations(gw_db)] == ["released"]
    (row,) = await all_calls(gw_db)
    assert (row.status, row.usd, row.tokens_out) == ("provider_error", 0, 0)
    assert row.reservation_id is not None


async def test_a_provider_error_not_marked_unbilled_keeps_the_reservation(gw, fake, gw_db):
    fake.script = [ProviderError(retryable=True)]
    with pytest.raises(ProviderError):
        await gw.call(req(alias="fix-cheap"))
    assert [r[1] for r in await reservations(gw_db)] == ["open"]
    assert [r.status for r in await all_calls(gw_db)] == ["provider_uncertain"]


async def test_provider_failure_with_unknown_billing_keeps_the_money_reserved(
    gw, fake, gw_db, ledger, db_clock
):
    fake.script = [RuntimeError("SECRET-boom")]
    with pytest.raises(ProviderError) as e:
        await gw.call(req(alias="fix-cheap"))
    assert e.value.retryable is False and "SECRET" not in repr(e.value.detail())
    ((rid, state, reserved, _),) = await open_reservations(gw_db)
    assert state == "open" and reserved > 0
    (row,) = await all_calls(gw_db)
    assert row.status == "provider_uncertain" and row.reservation_id == rid
    # the sweep marks it, and it keeps counting against the budget at its reserved amount
    db_clock.advance(minutes=16)
    assert await ledger.sweep_orphans() == 1
    assert [r[1] for r in await reservations(gw_db)] == ["orphaned"]
    assert (await cycle_spend(gw_db, FIRST_START)).open_reserved_usd == reserved


async def test_failures_are_stored_and_logged_by_error_type_only(
    gw, fake, gw_db, log_entries, db_as
):
    fake.script = [RuntimeError("SECRET-boom"), ProviderError(retryable=False)]
    for _ in range(2):
        with pytest.raises(ProviderError):
            await gw.call(req(alias="fix-cheap"))
    seen = repr(log_entries) + repr(
        [e.payload for _, e in await events_after(db_as("tars_readapi"), 0)]
    )
    assert "SECRET" not in seen
    assert [r.status for r in await all_calls(gw_db)] == [
        "provider_uncertain",
        "provider_uncertain",
    ]


@pytest.mark.parametrize(
    "usage",
    [
        SimpleNamespace(
            input_tokens=-1, output_tokens=5, cache_write_5m_tokens=0,
            cache_write_1h_tokens=0, cache_read_tokens=0,
        ),
        SimpleNamespace(
            input_tokens=5, output_tokens=True, cache_write_5m_tokens=0,
            cache_write_1h_tokens=0, cache_read_tokens=0,
        ),
        SimpleNamespace(
            input_tokens=5, output_tokens=2.5, cache_write_5m_tokens=0,
            cache_write_1h_tokens=0, cache_read_tokens=0,
        ),
        None,
    ],
    ids=["negative", "bool", "float", "missing"],
)  # fmt: skip
async def test_nonsense_usage_is_a_provider_error_and_the_reservation_stays_counted(
    gw, fake, gw_db, usage
):
    bad = ProviderResult("x", usage, 5, None, None, "m")
    fake.script = [bad]
    with pytest.raises(ProviderError) as e:
        await gw.call(req(alias="fix-cheap"))
    assert e.value.retryable is False
    ((_, state, reserved, settled),) = await reservations(gw_db)
    assert state == "open" and settled is None and reserved > 0  # not released, not settled at 0
    (row,) = await all_calls(gw_db)
    assert row.status == "usage_invalid" and row.usd == 0


async def test_usage_changed_after_construction_is_caught(gw, fake, gw_db):
    r = result("x")
    object.__setattr__(r.usage, "output_tokens", -3)
    fake.script = [r]
    with pytest.raises(ProviderError):
        await gw.call(req(alias="fix-cheap"))
    assert [x[1] for x in await reservations(gw_db)] == ["open"]


async def test_cancelled_during_the_provider_call_leaves_the_reservation_for_the_sweep(
    build_gateway, providers, gw_db, ledger, db_clock
):
    blocking = Blocking()
    gw = build_gateway(providers={**providers, "fake": blocking})
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await blocking.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await gw.aclose()
    # the provider may have billed: still reserved, no row claims a cost
    ((_, state, reserved, _),) = await reservations(gw_db)
    assert state == "open" and await all_calls(gw_db) == []
    db_clock.advance(minutes=16)
    assert await ledger.sweep_orphans() == 1
    assert (await cycle_spend(gw_db, FIRST_START)).open_reserved_usd == reserved


async def test_cancelled_while_reserving_releases_the_reservation_when_it_lands(
    build_gateway, ledger, gw_db, fake
):
    proxy = LedgerProxy(ledger, gate=asyncio.Event())
    gw = build_gateway(ledger=proxy)
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await proxy.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    proxy.gate.set()  # the reservation now commits, and nobody holds its id
    await gw.aclose()
    assert [r[1] for r in await reservations(gw_db)] == ["released"]
    assert fake.requests == []


async def test_cancelled_while_reserving_when_the_reservation_is_refused_leaves_nothing(
    build_gateway, ledger, gw_db, fake
):
    proxy = LedgerProxy(ledger, reserve=CycleChanged(), gate=asyncio.Event())
    gw = build_gateway(ledger=proxy)
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await proxy.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    proxy.gate.set()
    await gw.aclose()
    assert await reservations(gw_db) == [] and fake.requests == []


@pytest.mark.parametrize(
    ("error", "expected", "retryable"),
    [
        (SATimeout("pool"), LedgerBusy, True),
        (TimeoutError(), LedgerBusy, True),
        (InvalidRequestError("x"), LedgerUnavailable, False),
        (RuntimeError("SECRET"), GatewayInternalError, False),
        (dbapi(asyncpg.exceptions.DeadlockDetectedError("d")), LedgerBusy, True),
        (dbapi(asyncpg.exceptions.SerializationError("s")), LedgerBusy, True),
        (dbapi(wrapped(asyncpg.exceptions.DeadlockDetectedError("d"))), LedgerBusy, True),
        (CycleChanged(), LedgerBusy, True),
        (dbapi(asyncpg.exceptions.UndefinedTableError("t")), LedgerUnavailable, False),
        (ConnectionRefusedError(), LedgerUnavailable, False),
    ],
    ids=[
        "pool-timeout",
        "asyncio-timeout",
        "sqlalchemy-error",
        "unknown",
        "deadlock",
        "serialization",
        "wrapped-deadlock",
        "cycle-changed",
        "other-db",
        "refused",
    ],  # fmt: skip
)
async def test_reserve_failures_are_typed_and_say_whether_to_retry(
    build_gateway, ledger, fake, gw_db, error, expected, retryable
):
    gw = build_gateway(ledger=LedgerProxy(ledger, reserve=error))
    with pytest.raises(expected) as e:
        await gw.call(req(alias="fix-cheap"))
    assert e.value.retryable is retryable
    assert fake.requests == [] and await all_calls(gw_db) == []


async def test_a_run_capped_purpose_without_a_run_id_never_reaches_the_provider(gw, fake, gw_db):
    with pytest.raises(RunIdRequired):
        await gw.call(req(purpose="autopilot.fix", run_id=None, alias="fix-cheap"))
    assert fake.requests == [] and await reservations(gw_db) == []


async def test_a_failed_settlement_does_not_lose_a_paid_answer(
    build_gateway, ledger, fake, gw_db, log_entries
):
    fake.script = [result("answer")]
    gw = build_gateway(ledger=LedgerProxy(ledger, settle=RuntimeError("SECRET-settle")))
    r = await gw.call(req(alias="fix-cheap"))
    assert r.text == "answer"
    assert [x[1] for x in await reservations(gw_db)] == ["open"]  # still counted, at the worst case
    (row,) = await all_calls(gw_db)
    assert row.id == r.call_id and row.usd > 0
    assert "SECRET" not in repr(log_entries) and "gateway.settle_failed" in repr(log_entries)


async def test_a_deadlock_while_settling_is_retried(build_gateway, ledger, fake, gw_db):
    class Once(LedgerProxy):
        failed = False

        async def settle(self, *a):
            if not self.failed:
                self.failed = True
                raise dbapi(asyncpg.exceptions.DeadlockDetectedError("d"))
            return await super().settle(*a)

    fake.script = [result("answer")]
    gw = build_gateway(ledger=Once(ledger))
    await gw.call(req(alias="fix-cheap"))
    assert [x[1] for x in await reservations(gw_db)] == ["settled"]


class Gate:
    """Lets a test hold a coroutine at a chosen point and release it."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.open = asyncio.Event()

    async def wait(self) -> None:
        self.entered.set()
        await self.open.wait()


async def settled_at(db, usd: str):
    (r,) = await reservations(db)
    assert r[1] == "settled" and r[3] == D(usd), r
    return r


@pytest.mark.parametrize("failure", [RuntimeError, RecursionError, MemoryError])
async def test_a_failure_inside_output_checking_still_records_and_settles_the_call(
    gw, fake, gw_db, monkeypatch, failure
):
    def broken(*a):
        raise failure("SECRET")

    monkeypatch.setattr("tars.gateway.service.check_output", broken)
    fake.script = [result('{"category":"bug"}', tokens_in=1000, tokens_out=500)]
    with pytest.raises(GatewayInternalError):
        await gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA))
    await settled_at(gw_db, "0.002")
    (row,) = await all_calls(gw_db)
    assert (row.status, row.usd, row.tokens_in, row.tokens_out) == (
        "validation_error", D("0.002"), 1000, 500,
    )  # fmt: skip


async def test_a_failure_while_recording_still_settles_the_call(gw, fake, gw_db, monkeypatch):
    async def broken(db, row, call_id=None):
        raise RuntimeError("SECRET-database")

    monkeypatch.setattr("tars.gateway.service.record_call", broken)
    fake.script = [result("answer", tokens_in=1000, tokens_out=500)]
    with pytest.raises(GatewayInternalError):
        await gw.call(req(alias="fix-cheap"))
    await settled_at(gw_db, "0.002")
    assert await all_calls(gw_db) == []  # the row could not be written; the money is accounted


async def test_a_transient_failure_while_recording_is_retried_once(gw, fake, gw_db, monkeypatch):
    from tars.ledger.recorder import record_call as real

    failures = []

    async def flaky(db, row, call_id=None):
        if not failures:
            failures.append(1)
            raise RuntimeError("transient")
        return await real(db, row, call_id=call_id)

    monkeypatch.setattr("tars.gateway.service.record_call", flaky)
    fake.script = [result("answer", tokens_in=1000, tokens_out=500)]
    out = await gw.call(req(alias="fix-cheap"))
    await settled_at(gw_db, "0.002")
    (row,) = await all_calls(gw_db)
    assert row.id == out.call_id


async def test_cancelled_after_the_provider_returned_the_call_is_still_recorded_and_settled(
    build_gateway, fake, gw_db, monkeypatch
):
    from tars.ledger.recorder import record_call as real

    gate = Gate()

    async def held(db, row, call_id=None):
        await gate.wait()
        return await real(db, row, call_id=call_id)

    monkeypatch.setattr("tars.gateway.service.record_call", held)
    gw = build_gateway()
    fake.script = [result("answer", tokens_in=1000, tokens_out=500)]
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await gate.entered.wait()  # the provider has answered; the row is being written
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.open.set()
    await gw.aclose()
    await settled_at(gw_db, "0.002")
    (row,) = await all_calls(gw_db)
    assert row.status == "ok" and row.usd == D("0.002")


async def test_the_cost_error_branch_keeps_the_money_reserved(gw, fake, gw_db, monkeypatch):
    from tars.gateway.config import PriceTable, PriceTableError

    def broken(self, model, usage, *, batch):
        raise PriceTableError("no")

    monkeypatch.setattr(PriceTable, "cost", broken)
    fake.script = [result("answer")]
    with pytest.raises(GatewayInternalError):
        await gw.call(req(alias="fix-cheap"))
    assert [r[1] for r in await reservations(gw_db)] == ["open"]
    (row,) = await all_calls(gw_db)
    assert (row.status, row.usd) == ("cost_error", 0)


async def test_a_settlement_above_the_reservation_is_recorded_whole_and_alerted(
    gw, fake, gw_db, db_as
):
    from tars.core.events_query import events_after

    fake.script = [result("answer", tokens_in=10, tokens_out=1_000_000)]
    out = await gw.call(req(alias="fix-cheap", max_tokens=1, max_cost_usd=D("1")))
    ((_, state, reserved, settled),) = await reservations(gw_db)
    assert state == "settled" and settled == D("2.00001") and reserved < settled
    (row,) = await all_calls(gw_db)
    assert row.usd == D("2.00001") and out.usd == D("2.00001")  # never clipped to the reservation
    kinds = [
        e.payload["kind"]
        for _, e in await events_after(db_as("tars_readapi"), 0)
        if e.type == "alert.raised"
    ]
    assert kinds == ["settlement_exceeded_reservation"]


async def test_a_release_that_fails_leaves_the_reservation_open_and_the_error_typed(
    build_gateway, ledger, fake, gw_db, log_entries
):
    fake.script = [ProviderError(retryable=True, not_billed=True)]
    gw = build_gateway(ledger=LedgerProxy(ledger, release=RuntimeError("SECRET-release")))
    with pytest.raises(ProviderError):
        await gw.call(req(alias="fix-cheap"))
    assert [r[1] for r in await reservations(gw_db)] == ["open"]
    assert "gateway.release_failed" in repr(log_entries) and "SECRET" not in repr(log_entries)


async def test_aclose_waits_for_a_release_that_a_cancellation_interrupted(
    build_gateway, ledger, fake, gw_db
):
    gate = Gate()
    proxy = LedgerProxy(ledger, release_gate=gate)
    fake.script = [ProviderError(retryable=True, not_billed=True)]
    gw = build_gateway(ledger=proxy)
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await gate.entered.wait()  # the provider refused and the release is under way
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.open.set()
    await gw.aclose()
    assert [r[1] for r in await reservations(gw_db)] == ["released"]


class BrokenDb:
    """A database whose connection pool times out."""

    def session(self):
        raise SATimeout("pool exhausted: SECRET")


async def test_a_pool_timeout_while_registering_or_loading_a_prompt_is_typed(build_gateway, fake):
    gw = build_gateway(db=BrokenDb())
    with pytest.raises(LedgerBusy):
        await gw.register_prompt("core.smoke", "text")
    with pytest.raises(LedgerBusy):
        await gw.call(req(system_prompt_hash="a" * 64))
    assert fake.requests == []


async def test_a_pool_timeout_while_settling_does_not_lose_the_answer(
    build_gateway, ledger, fake, gw_db
):
    fake.script = [result("answer")]
    gw = build_gateway(ledger=LedgerProxy(ledger, settle=SATimeout("pool")))
    assert (await gw.call(req(alias="fix-cheap"))).text == "answer"
    assert [x[1] for x in await reservations(gw_db)] == ["open"]


async def test_a_pool_timeout_while_recording_still_settles(gw, fake, gw_db, monkeypatch):
    async def broken(db, row, call_id=None):
        raise SATimeout("pool")

    monkeypatch.setattr("tars.gateway.service.record_call", broken)
    fake.script = [result("answer", tokens_in=1000, tokens_out=500)]
    with pytest.raises(GatewayInternalError):
        await gw.call(req(alias="fix-cheap"))
    await settled_at(gw_db, "0.002")
