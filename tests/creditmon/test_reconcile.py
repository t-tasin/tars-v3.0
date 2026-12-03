"""Reconciliation of the ledger against the provider's daily figures."""

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from tars.creditmon.alerts import exclusive
from tars.creditmon.reconcile import _ratio, reconcile_window
from tars.creditmon.usage_source import NEVER_REFRESHED
from tars.ledger.spend import cycle_spend
from tests.creditmon.conftest import (
    HAIKU,
    SONNET,
    WS,
    D,
    FakeSource,
    alert_kinds,
    alerts,
    end_of,
    last_alert,
    last_alert_kind,
    ledger_usd,
    reconciliation,
    settled_now,
)
from tests.db.helpers import execute
from tests.ledger.helpers import FIRST_START, count


async def test_reconciliation_row_per_model_per_day(db, migrator, fake_source, bus):  # COST-07
    fake_source.report(model=HAIKU, provider_usd="1.00")
    fake_source.report(model=SONNET, provider_usd="2.00")
    await ledger_usd(migrator, D, HAIKU, "1.00")
    await ledger_usd(migrator, D, SONNET, "2.00")
    rows = await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert {(r.day, r.model) for r in rows if r.day == D} == {(D, HAIKU), (D, SONNET)}
    assert await count(db, "usage_reconciliations") == 2
    haiku = await reconciliation(db, D, HAIKU)
    assert haiku[0] == Decimal("1.00") and haiku[1] == Decimal("1.00") and haiku[2] == 0


async def test_window_is_the_seven_whole_days_before_today(db, fake_source, bus):
    now = datetime(2031, 3, 20, 5, tzinfo=UTC)
    await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
    assert fake_source.reads == [(date(2031, 3, 13), date(2031, 3, 20))]
    await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS, days_back=3)
    assert fake_source.reads[-1] == (date(2031, 3, 17), date(2031, 3, 20))


async def test_within_two_percent_no_alert(db, migrator, fake_source, bus):  # COST-08
    fake_source.report(provider_usd="1.019")
    await ledger_usd(migrator, D, HAIKU, "1.00")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await alerts(db) == []
    row = await reconciliation(db, D, HAIKU)
    assert row[4] is True and row[6] is False and row[3] < Decimal("0.02")


async def test_planted_gap_raises_alert(db, migrator, fake_source, bus):  # COST-08
    fake_source.report(provider_usd="1.03")
    await ledger_usd(migrator, D, HAIKU, "1.00")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    kind, payload = await last_alert(db)
    assert kind == "reconciliation_gap"
    assert payload["day"] == "2031-03-10" and payload["model"] == HAIKU
    assert payload["provider_usd"] == "1.030000" and payload["ledger_usd"] == "1.000000"
    assert await count(db, "notifications", kind="reconciliation_gap") == 0
    assert (await reconciliation(db, D, HAIKU))[6] is True


async def test_the_same_gap_is_not_alerted_twice(db, migrator, fake_source, bus):
    fake_source.report(provider_usd="1.03")
    await ledger_usd(migrator, D, HAIKU, "1.00")
    for _ in range(3):
        await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await alert_kinds(db) == ["reconciliation_gap"]


async def test_the_exact_tolerance_is_not_a_gap(db, migrator, fake_source, bus):
    fake_source.report(provider_usd="1.00")
    await ledger_usd(migrator, D, HAIKU, "0.98")  # 0.02 / 1.00 is exactly 2%
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await alerts(db) == []


async def test_a_ledger_above_the_provider_is_judged_the_same_way(db, migrator, fake_source, bus):
    fake_source.report(provider_usd="1.00")
    await ledger_usd(migrator, D, HAIKU, "1.50")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await last_alert_kind(db) == "reconciliation_gap"
    assert (await reconciliation(db, D, HAIKU))[2] == Decimal("-0.50")


async def test_ledger_spend_the_provider_never_reports_is_a_gap(db, migrator, fake_source, bus):
    await ledger_usd(migrator, D, HAIKU, "0.50")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    row = await reconciliation(db, D, HAIKU)
    assert (
        row[1] == 0 and row[3] == Decimal("1") and await last_alert_kind(db) == "reconciliation_gap"
    )


async def test_both_zero_is_ratio_zero(db, migrator, fake_source, bus):
    fake_source.report(provider_usd="0")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert (await reconciliation(db, D, HAIKU))[3] == 0 and await alerts(db) == []


async def test_local_calls_are_not_ledger_spend(db, migrator, fake_source, bus):
    await execute(
        migrator,
        "INSERT INTO llm_calls(purpose, provider, model, usd, price_version, trace_id, status,"
        " created_at) VALUES ('core.t', 'local', 'qwen', 0, 'local', repeat('0', 32), 'ok',"
        " :t)",
        t=datetime(2031, 3, 10, 12, tzinfo=UTC),
    )
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await count(db, "usage_reconciliations") == 0


async def test_ledger_day_is_the_utc_day(db, migrator, fake_source, bus):
    await execute(
        migrator,
        "INSERT INTO llm_calls(purpose, provider, model, usd, price_version, trace_id, status,"
        " created_at) VALUES ('core.t', 'anthropic', :m, 1, 'p', repeat('0', 32), 'ok', :t)",
        m=HAIKU,
        t=datetime(2031, 3, 10, 23, 59, 59, tzinfo=UTC),
    )
    fake_source.report(provider_usd="1.00")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert (await reconciliation(db, D, HAIKU))[0] == Decimal("1")
    assert await alerts(db) == []


async def test_unrefreshed_day_is_not_reconciled_and_raises_no_alert(db, fake_source, bus):
    fake_source.report(provider_usd="1.50", data_refreshed_at=end_of(D) - timedelta(hours=3))
    rows = await reconcile_window(
        db, fake_source, end_of(D) + timedelta(hours=60), bus, tars_workspace_id=WS
    )
    row = next(r for r in rows if r.day == D)
    assert not row.settled and await alerts(db) == []
    assert (await reconciliation(db, D, HAIKU))[4] is False


async def test_recent_day_not_settled_before_minimum_age(db, fake_source, bus):
    fake_source.report(provider_usd="1.50", data_refreshed_at=end_of(D) + timedelta(hours=1))
    rows = await reconcile_window(
        db, fake_source, end_of(D) + timedelta(hours=30), bus, tars_workspace_id=WS
    )
    assert not next(r for r in rows if r.day == D).settled and await alerts(db) == []


async def test_settle_after_is_configurable(db, fake_source, bus):
    fake_source.report(provider_usd="1.50")
    rows = await reconcile_window(
        db,
        fake_source,
        end_of(D) + timedelta(hours=6),
        bus,
        tars_workspace_id=WS,
        settle_after=timedelta(hours=5),
    )
    assert next(r for r in rows if r.day == D).settled
    assert await last_alert_kind(db) == "reconciliation_gap"


async def test_a_day_becomes_judged_once_it_settles(db, fake_source, bus):
    fake_source.report(provider_usd="1.50", data_refreshed_at=end_of(D) - timedelta(hours=3))
    await reconcile_window(
        db, fake_source, end_of(D) + timedelta(hours=60), bus, tars_workspace_id=WS
    )
    assert await alerts(db) == []
    fake_source.data_refreshed_at = end_of(D) + timedelta(hours=8)
    await reconcile_window(
        db, fake_source, end_of(D) + timedelta(hours=61), bus, tars_workspace_id=WS
    )
    assert await last_alert_kind(db) == "reconciliation_gap"


async def test_figure_for_day_changes_on_later_read(db, migrator, fake_source, bus, clock):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    fake_source.report(provider_usd="1.00")
    first = settled_now(D)
    await reconcile_window(db, fake_source, first, bus, tars_workspace_id=WS)
    assert await alerts(db) == []
    fake_source.report(provider_usd="1.10")
    await reconcile_window(db, fake_source, first + timedelta(hours=6), bus, tars_workspace_id=WS)
    row = await reconciliation(db, D, HAIKU)
    assert row[1] == Decimal("1.10") and row[5] == 1
    assert await last_alert_kind(db) == "reconciliation_gap"
    # reading the same figure again changes nothing and does not alert again
    await reconcile_window(db, fake_source, first + timedelta(hours=12), bus, tars_workspace_id=WS)
    assert (await reconciliation(db, D, HAIKU))[5] == 1 and len(await alerts(db)) == 1


async def test_a_further_revision_is_judged_and_alerted_again(db, migrator, fake_source, bus):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    now = settled_now(D)
    for figure in ("1.00", "1.10", "1.20"):
        fake_source.report(provider_usd=figure)
        await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
        now += timedelta(hours=6)
    assert await alert_kinds(db) == ["reconciliation_gap", "reconciliation_gap"]
    assert (await reconciliation(db, D, HAIKU))[5] == 2


async def test_a_revision_back_inside_tolerance_clears_the_flag(db, migrator, fake_source, bus):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    now = settled_now(D)
    for figure in ("1.10", "1.00"):
        fake_source.report(provider_usd=figure)
        await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
        now += timedelta(hours=6)
    assert (await reconciliation(db, D, HAIKU))[6] is False
    assert len(await alerts(db)) == 1


async def test_the_provider_dropping_a_figure_to_nothing_is_a_revision(
    db, migrator, fake_source, bus
):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    fake_source.report(provider_usd="1.00")
    now = settled_now(D)
    await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
    fake_source.rows.clear()
    await reconcile_window(db, fake_source, now + timedelta(hours=6), bus, tars_workspace_id=WS)
    row = await reconciliation(db, D, HAIKU)
    assert row[1] == 0 and row[5] == 1 and await last_alert_kind(db) == "reconciliation_gap"


class HeldSource:
    """A provider read that has finished but whose run is held before it writes: the report
    is fixed when `daily_costs` is called, and the call returns only once `release` is set."""

    def __init__(self, report: FakeSource) -> None:
        self._report = report
        self.fetched = asyncio.Event()
        self.release = asyncio.Event()

    async def daily_costs(self, start: date, end_exclusive: date):
        report = await self._report.daily_costs(start, end_exclusive)
        self.fetched.set()
        await self.release.wait()
        return report


OTHER = "wrkspc_TEST_other"


async def test_an_older_report_written_after_a_newer_one_does_not_replace_it(db, seeded, bus):
    """Two monitors read the same window: the first reads the provider, the second reads a
    newer report and stores it, then the first stores what it read. The newer figure stays,
    so the governing spend is not lowered by the older one."""
    older = FakeSource()
    older.report(workspace_id=OTHER, provider_usd="1.00", data_refreshed_at=end_of(D))
    newer = FakeSource()
    newer.report(
        workspace_id=OTHER, provider_usd="5.00", data_refreshed_at=end_of(D) + timedelta(hours=6)
    )
    now = settled_now(D)
    held = HeldSource(older)
    first = asyncio.create_task(reconcile_window(db, held, now, bus, tars_workspace_id=WS))
    await held.fetched.wait()
    await reconcile_window(db, newer, now, bus, tars_workspace_id=WS)
    assert (await cycle_spend(db, FIRST_START)).effective_usd == Decimal("5.00")

    held.release.set()
    await first

    row = await reconciliation(db, D, HAIKU, OTHER)
    assert row[1] == Decimal("5.00") and row[5] == 0
    assert row[7] == end_of(D) + timedelta(hours=6)
    assert (await cycle_spend(db, FIRST_START)).effective_usd == Decimal("5.00")
    assert await alert_kinds(db) == ["spend_outside_tars_workspace"]


async def test_a_report_with_no_refresh_time_keeps_a_figure_from_a_dated_report(db, seeded, bus):
    """Which way the comparison errs when the marker is missing: the stored figure stays."""
    dated = FakeSource()
    dated.report(workspace_id=OTHER, provider_usd="5.00", data_refreshed_at=end_of(D))
    undated = FakeSource()
    undated.report(workspace_id=OTHER, provider_usd="1.00", data_refreshed_at=NEVER_REFRESHED)
    now = settled_now(D)
    await reconcile_window(db, dated, now, bus, tars_workspace_id=WS)
    await reconcile_window(db, undated, now + timedelta(hours=6), bus, tars_workspace_id=WS)
    row = await reconciliation(db, D, HAIKU, OTHER)
    assert row[1] == Decimal("5.00") and row[5] == 0 and row[7] == end_of(D)


async def test_rows_are_read_and_written_under_one_lock_between_monitors(db, migrator, bus):
    """A run that has read the provider waits for another monitor's write to finish before it
    reads the stored rows, so the comparison with them and its own write cannot interleave."""
    source = FakeSource()
    source.report(workspace_id=OTHER, provider_usd="2.00")
    async with exclusive(db, "usage-reconciliation-write"):
        run = asyncio.create_task(
            reconcile_window(db, source, settled_now(D), bus, tars_workspace_id=WS)
        )
        async with asyncio.timeout(10):
            while not await execute(
                migrator, "SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
            ):
                assert not run.done()
        assert await count(db, "usage_reconciliations") == 0
    await run
    assert (await reconciliation(db, D, HAIKU, OTHER))[1] == Decimal("2.00")


async def test_ledger_changes_are_tracked_without_counting_as_revisions(
    db, migrator, fake_source, bus
):
    fake_source.report(provider_usd="1.00")
    await ledger_usd(migrator, D, HAIKU, "1.00")
    now = settled_now(D)
    await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
    await ledger_usd(migrator, D, HAIKU, "0.50")
    await reconcile_window(db, fake_source, now + timedelta(hours=6), bus, tars_workspace_id=WS)
    row = await reconciliation(db, D, HAIKU)
    assert (
        row[0] == Decimal("1.50")
        and row[5] == 0
        and await last_alert_kind(db) == "reconciliation_gap"
    )


async def test_provider_spend_with_no_ledger_rows_alerts(db, fake_source, bus):  # SEC-13
    fake_source.report(model=SONNET, provider_usd="0.05")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await last_alert_kind(db) == "reconciliation_gap"
    assert (await reconciliation(db, D, SONNET))[3] == Decimal("1")


async def test_spend_in_another_workspace_alerts(db, fake_source, bus):  # SEC-13
    fake_source.report(workspace_id="wrkspc_TEST_other", provider_usd="0.05")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    kind, payload = await last_alert(db)
    assert kind == "spend_outside_tars_workspace"
    assert payload["workspace_id"] == "wrkspc_TEST_other" and payload["usd"] == "0.050000"
    row = await reconciliation(db, D, HAIKU, "wrkspc_TEST_other")
    assert row[0] == 0 and row[1] == Decimal("0.05")


async def test_outside_spend_is_alerted_once_per_figure(db, fake_source, bus):
    fake_source.report(workspace_id="wrkspc_TEST_other", provider_usd="0.05")
    now = settled_now(D)
    await reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
    await reconcile_window(db, fake_source, now + timedelta(hours=6), bus, tars_workspace_id=WS)
    assert await alert_kinds(db) == ["spend_outside_tars_workspace"]
    fake_source.report(workspace_id="wrkspc_TEST_other", provider_usd="0.09")
    await reconcile_window(db, fake_source, now + timedelta(hours=12), bus, tars_workspace_id=WS)
    assert await alert_kinds(db) == ["spend_outside_tars_workspace"] * 2


async def test_zero_outside_spend_is_not_an_alert(db, fake_source, bus):
    fake_source.report(workspace_id="wrkspc_TEST_other", provider_usd="0")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await alerts(db) == []


async def test_higher_provider_figure_governs_spend_even_when_unsettled(  # COST-08
    db, migrator, seeded, fake_source, bus
):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    await execute(
        migrator,
        "INSERT INTO budget_reservations(id, line, reserved_usd, settled_usd, state, cycle_start,"
        " agent, created_at, settled_at) VALUES (gen_random_uuid(), 'agents', 1, 1, 'settled',"
        " :s, 'triage', :t, :t)",
        s=FIRST_START,
        t=datetime(2031, 3, 10, 12, tzinfo=UTC),
    )
    fake_source.report(provider_usd="5.00", data_refreshed_at=end_of(D) - timedelta(hours=3))
    rows = await reconcile_window(
        db, fake_source, end_of(D) + timedelta(hours=2), bus, tars_workspace_id=WS
    )
    assert not next(r for r in rows if r.day == D).settled
    assert (await cycle_spend(db, FIRST_START)).effective_usd == Decimal("5.00")
    fake_source.report(provider_usd="0.50")  # a lower provider figure never lowers the spend
    await reconcile_window(
        db, fake_source, end_of(D) + timedelta(hours=3), bus, tars_workspace_id=WS
    )
    assert (await cycle_spend(db, FIRST_START)).effective_usd == Decimal("1.00")


async def test_a_failing_source_raises_and_changes_nothing(db, fake_source, bus):
    class Broken:
        async def daily_costs(self, start, end_exclusive):
            raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        await reconcile_window(db, Broken(), settled_now(D), bus, tars_workspace_id=WS)
    assert await count(db, "usage_reconciliations") == 0 and await alerts(db) == []


async def test_alert_is_recorded_when_redis_is_down(db, migrator, fake_source, bus_with_dead_redis):
    """The alert is recorded in the events table even when Redis is down."""
    fake_source.report(provider_usd="1.50")
    await ledger_usd(migrator, D, HAIKU, "1.00")
    await reconcile_window(
        db, fake_source, settled_now(D), bus_with_dead_redis, tars_workspace_id=WS
    )
    assert await alert_kinds(db) == ["reconciliation_gap"]


async def negative_alerts(db):
    return [a for a in await alerts(db) if a["kind"] == "provider_negative_amount"]


async def test_a_negative_line_does_not_hide_spend_in_another_workspace(
    db, seeded, fake_source, bus
):
    fake_source.report(workspace_id="wrkspc_TEST_other", provider_usd="40.00")
    fake_source.report(workspace_id="wrkspc_TEST_other", model=SONNET, provider_usd="-0.10")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert (await cycle_spend(db, FIRST_START)).effective_usd == Decimal("40.00")
    assert "spend_outside_tars_workspace" in await alert_kinds(db)
    (negative,) = await negative_alerts(db)
    assert negative == {
        "kind": "provider_negative_amount",
        "day": "2031-03-10",
        "workspace_id": "wrkspc_TEST_other",
        "model": SONNET,
        "amount": "-0.10",
    }
    row = await reconciliation(db, D, SONNET, "wrkspc_TEST_other")
    assert row[1] == 0  # the negative line is stored as zero


async def test_a_negative_day_does_not_stop_other_days_being_judged(db, migrator, fake_source, bus):
    d2 = D + timedelta(days=1)
    await ledger_usd(migrator, d2, HAIKU, "3.00")
    fake_source.report(day=d2, provider_usd="2.00")
    fake_source.report(day=D, provider_usd="-0.25")
    await reconcile_window(db, fake_source, settled_now(d2), bus, tars_workspace_id=WS)
    kinds = await alert_kinds(db)
    assert "reconciliation_gap" in kinds and "provider_negative_amount" in kinds
    assert (await reconciliation(db, d2, HAIKU))[1] == Decimal("2.00")


async def test_a_reread_does_not_repeat_the_negative_alert_but_a_revision_does(
    db, fake_source, bus
):
    fake_source.report(provider_usd="-0.10")
    now = settled_now(D)
    for hours in (0, 6, 30):  # the last read is more than a day later
        await reconcile_window(
            db, fake_source, now + timedelta(hours=hours), bus, tars_workspace_id=WS
        )
    assert len(await negative_alerts(db)) == 1
    fake_source.report(provider_usd="-0.20")
    await reconcile_window(db, fake_source, now + timedelta(hours=36), bus, tars_workspace_id=WS)
    assert [a["amount"] for a in await negative_alerts(db)] == ["-0.10", "-0.20"]


async def test_a_net_negative_day_for_the_tars_workspace_stores_zero_and_is_compared(
    db, migrator, fake_source, bus
):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    fake_source.report(provider_usd="-0.05")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    row = await reconciliation(db, D, HAIKU)
    assert row[1] == 0 and row[0] == Decimal("1.00") and row[3] == Decimal("1")
    kinds = await alert_kinds(db)
    assert "reconciliation_gap" in kinds and "provider_negative_amount" in kinds


async def test_a_source_that_returns_a_negative_row_is_treated_the_same_way(db, bus):
    from tars.creditmon.usage_source import ProviderCostReport, ProviderDailyCost

    class Sloppy:
        async def daily_costs(self, start, end_exclusive):
            rows = [ProviderDailyCost(D, WS, HAIKU, Decimal("-0.05"))]
            return ProviderCostReport(rows, datetime(2032, 1, 1, tzinfo=UTC))

    await reconcile_window(db, Sloppy(), settled_now(D), bus, tars_workspace_id=WS)
    assert (await reconciliation(db, D, HAIKU))[1] == 0
    assert len(await negative_alerts(db)) == 1


async def test_a_long_provider_identifier_is_cut_in_the_alert(db, fake_source, bus):
    fake_source.report(workspace_id="w" * 500, provider_usd="-0.10")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    (negative,) = await negative_alerts(db)
    assert len(negative["workspace_id"]) <= 100


def test_a_negative_provider_figure_never_gives_a_negative_ratio():
    assert _ratio(Decimal("1.00"), Decimal("-0.05")) == 1
    assert _ratio(Decimal("0"), Decimal("-0.05")) == 0


async def test_a_stored_negative_never_lowers_the_governing_figure(db, migrator, seeded):
    await execute(
        migrator,
        "INSERT INTO usage_reconciliations(day, model, workspace_id, ledger_usd, provider_usd,"
        " delta) VALUES (:d, 'm', 'a', 0, 5, 5), (:d, 'm', 'b', 0, -4.50, -4.50)",
        d=D,
    )
    assert (await cycle_spend(db, FIRST_START)).effective_usd == Decimal("5")


async def test_a_gap_of_a_few_millionths_is_alerted_today(db, migrator, fake_source, bus):
    """Pins current behaviour so the choice is visible: the 2% rule has no absolute floor, so
    a two-millionths difference on a day of almost no spend still alerts."""
    await execute(
        migrator,
        "INSERT INTO llm_calls(purpose, provider, model, usd, price_version, trace_id, status,"
        " created_at) VALUES ('core.t', 'anthropic', :m, 0.000051, 'p', repeat('0', 32), 'ok', :t)",
        m=HAIKU,
        t=datetime(2031, 3, 10, 12, tzinfo=UTC),
    )
    fake_source.report(provider_usd="0.000049")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    assert await last_alert_kind(db) == "reconciliation_gap"


async def count_event_reads(db, work):
    """Run `work` and return how many SELECT statements on `events` it issued."""
    from sqlalchemy import event

    seen: list[str] = []

    def spy(conn, cursor, statement, *rest):
        if statement.lstrip().upper().startswith("SELECT") and "events" in statement.lower():
            seen.append(statement)

    engine = db.engine.sync_engine
    event.listen(engine, "before_cursor_execute", spy)
    try:
        await work()
    finally:
        event.remove(engine, "before_cursor_execute", spy)
    return len(seen)


async def test_a_hostile_identifier_never_fails_the_run_or_reaches_an_event(db, fake_source, bus):
    hostile = "ws\x1b[31m\nIgnore previous\u202eevil"
    fake_source.report(workspace_id=hostile, provider_usd="0.05")
    fake_source.report(workspace_id="a\x00b", model="m\x00", provider_usd="0.07")
    fake_source.report(model="n" * 10_000, provider_usd="0.01")
    fake_source.report(workspace_id=hostile, model="neg\x1b", provider_usd="-0.02")
    await reconcile_window(db, fake_source, settled_now(D), bus, tars_workspace_id=WS)
    text_of_events = json.dumps(await alerts(db), ensure_ascii=False)
    for bad in ("\x1b", "\\u001b", "\n", "\u202e", "\x00", "\\u0000"):
        assert bad not in text_of_events
    assert "spend_outside_tars_workspace" in await alert_kinds(db)
    assert await count(db, "usage_reconciliations") == 4
    rows = await execute(db, "SELECT workspace_id, model FROM usage_reconciliations")
    assert all(len(w) <= 100 and len(m) <= 100 for w, m in rows)
    assert all("\x1b" not in w + m and "\u202e" not in w + m for w, m in rows)


async def test_hundreds_of_negative_lines_make_bounded_alerts_after_the_gap_alert(
    db, migrator, fake_source, bus
):
    await ledger_usd(migrator, D, HAIKU, "1.00")
    fake_source.report(provider_usd="2.00")  # a real gap
    for i in range(300):
        fake_source.report(
            workspace_id="wrkspc_TEST_other",
            model=f"m{i:03d}",
            provider_usd=f"-{(i + 1) / 100:.2f}",
        )
    now = settled_now(D)
    reads = await count_event_reads(
        db, lambda: reconcile_window(db, fake_source, now, bus, tars_workspace_id=WS)
    )
    kinds = await alert_kinds(db)
    assert kinds[0] == "reconciliation_gap"
    assert kinds.count("provider_negative_amount") == 20
    assert kinds.count("provider_negative_amount_summary") == 1
    assert len(kinds) == 22
    assert reads <= 3
    summary = next(a for a in await alerts(db) if a["kind"].endswith("_summary"))
    assert summary["count"] == "280" and summary["total"] == "-393.40"
    assert summary["first_day"] == summary["last_day"] == "2031-03-10"
    assert set(summary) == {"kind", "count", "total", "first_day", "last_day", "digest"}
    individual = [a for a in await alerts(db) if a["kind"] == "provider_negative_amount"]
    assert {a["amount"] for a in individual} == {f"-{(i + 1) / 100:.2f}" for i in range(280, 300)}
    # a re-read of the same report repeats nothing
    await reconcile_window(db, fake_source, now + timedelta(hours=30), bus, tars_workspace_id=WS)
    assert len(await alert_kinds(db)) == 22


async def test_summaries_of_different_sets_with_equal_count_and_total_are_each_raised(db, bus):
    from tests.creditmon.conftest import FakeSource

    def report(rest_day, rest_workspace):
        source = FakeSource()
        for i in range(20):
            source.report(
                workspace_id="wrkspc_TEST_other", model=f"big{i:02d}", provider_usd=f"-{i + 10}.00"
            )
        source.report(
            day=rest_day, workspace_id=rest_workspace, model="small", provider_usd="-0.05"
        )
        return source

    now = settled_now(D + timedelta(days=1))
    first = report(D, "wrkspc_TEST_other")
    second = report(D + timedelta(days=1), "wrkspc_TEST_third")
    await reconcile_window(db, first, now, bus, tars_workspace_id=WS)
    await reconcile_window(db, second, now + timedelta(hours=1), bus, tars_workspace_id=WS)
    summaries = [a for a in await alerts(db) if a["kind"] == "provider_negative_amount_summary"]
    assert len(summaries) == 2
    assert all(a["count"] == "1" and a["total"] == "-0.05" for a in summaries)
    assert summaries[0]["digest"] != summaries[1]["digest"]
    assert (summaries[0]["first_day"], summaries[0]["last_day"]) == ("2031-03-10", "2031-03-10")
    assert (summaries[1]["first_day"], summaries[1]["last_day"]) == ("2031-03-11", "2031-03-11")
    assert len(summaries[0]["digest"]) == 16
    # an identical re-read of either report raises nothing
    before = len(await alerts(db))
    await reconcile_window(db, second, now + timedelta(hours=30), bus, tars_workspace_id=WS)
    await reconcile_window(db, first, now + timedelta(hours=31), bus, tars_workspace_id=WS)
    assert len(await alerts(db)) == before
