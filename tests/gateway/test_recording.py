"""The call's row: written once, never silently lost, and never in the way of settlement."""

import asyncio
import gc
from decimal import Decimal

import pytest

from tars.core.events_query import events_after
from tars.gateway.errors import GatewayInternalError, ProviderError
from tars.ledger.recorder import record_call as real_record_call
from tests.gateway.helpers import all_calls, req, reservations, result

D = Decimal


async def alerts(db_as) -> list:
    return [e for _, e in await events_after(db_as("tars_readapi"), 0) if e.type == "alert.raised"]


async def test_a_call_settled_but_not_recorded_raises_an_alert_with_identifiers_and_amount_only(
    gw, fake, gw_db, db_as, monkeypatch
):
    async def broken(db, row, call_id=None):
        raise RuntimeError("SECRET-database")

    monkeypatch.setattr("tars.gateway.service.record_call", broken)
    fake.script = [result("PRIVATE-COMPLETION", tokens_in=1000, tokens_out=500)]
    with pytest.raises(GatewayInternalError):
        await gw.call(req(alias="fix-cheap"))
    ((rid, state, _, settled),) = await reservations(gw_db)
    assert state == "settled" and settled == D("0.002")
    (alert,) = await alerts(db_as)
    p = alert.payload
    assert p["kind"] == "call_not_recorded"
    assert (p["reservation_id"], p["alias"], p["model"]) == (str(rid), "fix-cheap", "fake-tiered")
    assert D(p["usd"]) == D("0.002") and p["run_id"] and p["call_id"]
    assert "SECRET" not in repr(p) and "PRIVATE" not in repr(p)


async def test_a_retried_insert_after_a_lost_acknowledgement_adds_no_second_row(
    gw, fake, gw_db, monkeypatch
):
    calls = []

    async def commits_then_fails(db, row, call_id=None):
        calls.append(call_id)
        await real_record_call(db, row, call_id=call_id)
        if len(calls) == 1:
            raise RuntimeError("acknowledgement lost")
        return call_id

    monkeypatch.setattr("tars.gateway.service.record_call", commits_then_fails)
    fake.script = [result("answer")]
    out = await gw.call(req(alias="fix-cheap"))
    assert len(calls) == 2 and calls[0] == calls[1] == out.call_id
    (row,) = await all_calls(gw_db)
    assert row.id == out.call_id


async def test_an_error_while_building_the_record_cannot_skip_settlement(
    gw, fake, gw_db, monkeypatch
):
    def broken(**kw):
        raise RuntimeError("cannot build")

    monkeypatch.setattr("tars.gateway.recording.LlmCallRecord", broken)
    fake.script = [result("answer", tokens_in=1000, tokens_out=500)]
    with pytest.raises(GatewayInternalError):
        await gw.call(req(alias="fix-cheap"))
    ((_, state, _, settled),) = await reservations(gw_db)
    assert state == "settled" and settled == D("0.002")


async def test_a_cancellation_during_the_failure_path_record_does_not_lose_the_row(
    build_gateway, fake, gw_db, monkeypatch
):
    entered, release = asyncio.Event(), asyncio.Event()

    async def held(db, row, call_id=None):
        entered.set()
        await release.wait()
        return await real_record_call(db, row, call_id=call_id)

    monkeypatch.setattr("tars.gateway.service.record_call", held)
    gw = build_gateway()
    fake.script = [ProviderError(retryable=True, not_billed=True)]
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await gw.aclose()
    (row,) = await all_calls(gw_db)
    assert row.status == "provider_error"
    assert [r[1] for r in await reservations(gw_db)] == ["released"]


async def test_a_failure_of_the_finishing_task_after_its_caller_left_is_retrieved_and_logged(
    build_gateway, fake, gw_db, monkeypatch, log_entries
):
    entered, release = asyncio.Event(), asyncio.Event()

    async def held(db, row, call_id=None):
        entered.set()
        await release.wait()
        return await real_record_call(db, row, call_id=call_id)

    def broken_check(*a):
        raise RuntimeError("SECRET-check")

    monkeypatch.setattr("tars.gateway.service.record_call", held)
    monkeypatch.setattr("tars.gateway.service.check_output", broken_check)
    unretrieved = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: unretrieved.append(ctx))
    gw = build_gateway()
    fake.script = [result('{"category":"bug"}')]
    from tests.gateway.helpers import TRIAGE_SCHEMA

    task = asyncio.create_task(gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA)))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await gw.aclose()
    gc.collect()
    await asyncio.sleep(0)
    assert unretrieved == []
    # logged once, where it happened and by its own type; not again when the task ends
    errors = [e for e in log_entries if e.get("log_level") == "error"]
    assert [(e["event"], e["error"]) for e in errors] == [
        ("gateway.output_check_failed", "RuntimeError")
    ]
    assert "SECRET" not in repr(log_entries)


async def test_a_cancellation_during_the_unbilled_release_does_not_skip_the_failure_row(
    build_gateway, fake, gw_db, monkeypatch
):
    from tars.ledger.reservations import Ledger

    entered, release = asyncio.Event(), asyncio.Event()
    real_release = Ledger.release

    async def held(self, reservation_id):
        entered.set()
        await release.wait()
        return await real_release(self, reservation_id)

    monkeypatch.setattr(Ledger, "release", held)
    gw = build_gateway()
    fake.script = [ProviderError(retryable=True, not_billed=True)]
    task = asyncio.create_task(gw.call(req(alias="fix-cheap")))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await gw.aclose()
    (row,) = await all_calls(gw_db)
    assert row.status == "provider_error"
    assert [r[1] for r in await reservations(gw_db)] == ["released"]


async def test_a_failure_of_the_failure_record_task_is_retrieved_and_the_caller_keeps_its_error(
    build_gateway, fake, gw_db, monkeypatch, log_entries
):
    async def broken(self, *args, **kwargs):
        raise RuntimeError("SECRET-record")

    monkeypatch.setattr("tars.gateway.recording.Recorder.record", broken)
    unretrieved = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: unretrieved.append(ctx))
    gw = build_gateway()
    fake.script = [ProviderError(retryable=True, not_billed=True)]
    with pytest.raises(ProviderError):  # the typed error, not the recording failure
        await gw.call(req(alias="fix-cheap"))
    await gw.aclose()
    gc.collect()
    await asyncio.sleep(0)
    assert unretrieved == []
    entries = [e for e in log_entries if e.get("event") == "gateway.task_failed"]
    assert [e["error"] for e in entries] == ["RuntimeError"]
    assert "SECRET" not in repr(log_entries)
