"""The credit monitor process without an Admin key, and with one."""

from datetime import UTC, datetime, timedelta

from pydantic import SecretStr

from tars.creditmon.main import CreditmonSettings, build_creditmon
from tars.ledger.reservations import Ledger
from tests.creditmon.conftest import FakeSource, alert_kinds, alerts
from tests.ledger.helpers import count

FAKE_DSN = "postgresql://tars_creditmon:x@127.0.0.1:1/tars"


def settings(
    admin_key: str | None, workspace: str | None = "wrkspc_TEST_tars"
) -> CreditmonSettings:
    return CreditmonSettings(
        _env_file=None,
        database_dsn=FAKE_DSN,
        redis_url="redis://127.0.0.1:1/0",
        anthropic_admin_key=SecretStr(admin_key) if admin_key else None,
        anthropic_workspace_id=workspace,
    )


def app_for(cfg, db, bus, budget, clock=None, source=None):
    ledger = Ledger(db, budget, bus)
    kwargs = {"clock": clock} if clock else {}
    return build_creditmon(
        cfg, db=db, bus=bus, budget=budget, ledger=ledger, source=source, **kwargs
    )


async def test_creditmon_runs_without_admin_key(db, bus, budget, log_entries):
    app = app_for(settings(None), db, bus, budget)
    await app.announce_start()
    jobs = app.scheduled_jobs()
    assert "reconcile_window" not in jobs
    assert {"check_thresholds", "sweep_orphans", "check_cycle_boundary"} <= set(jobs)
    assert any(e["event"] == "reconcile.disabled_no_admin_key" for e in log_entries)
    assert await alert_kinds(db) == ["reconciliation_unavailable"]


async def test_the_unavailable_alert_is_once_a_day(db, bus, budget):
    clock_now = [datetime(2031, 3, 10, 6, tzinfo=UTC)]
    app = app_for(settings(None), db, bus, budget, clock=lambda: clock_now[0])
    for hour in (6, 7, 8, 20):  # the hourly job and a restart inside one day
        clock_now[0] = datetime(2031, 3, 10, hour, tzinfo=UTC)
        await app.announce_start()
    assert await alert_kinds(db) == ["reconciliation_unavailable"]
    clock_now[0] = datetime(2031, 3, 11, 7, tzinfo=UTC)
    await app.announce_start()
    assert await alert_kinds(db) == ["reconciliation_unavailable"] * 2


async def test_with_a_key_reconciliation_is_scheduled_at_half_past_every_sixth_hour(
    db, bus, budget
):
    app = app_for(settings("sk-ant-admin-test-FAKE"), db, bus, budget, source=FakeSource())
    assert "reconcile_window" in app.scheduled_jobs()
    assert "reconciliation_unavailable" not in app.scheduled_jobs()
    job = app.job("reconcile_window")
    fields = {f.name: str(f) for f in job.trigger.fields}
    assert fields["hour"] == "0,6,12,18" and fields["minute"] == "30"
    await app.announce_start()
    assert await alerts(db) == []


async def test_the_frequent_jobs_run_every_minute(db, bus, budget):
    app = app_for(settings(None), db, bus, budget)
    for name in ("check_thresholds", "sweep_orphans", "check_cycle_boundary"):
        fields = {f.name: str(f) for f in app.job(name).trigger.fields}
        assert fields["second"] == "0" and fields["minute"] == "*", name


async def test_a_job_that_fails_is_logged_and_does_not_stop_the_process(
    db, bus, budget, log_entries
):
    class Broken(FakeSource):
        async def daily_costs(self, start, end_exclusive):
            raise RuntimeError("secret-looking sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUV")

    app = app_for(settings("sk-ant-admin-test-FAKE"), db, bus, budget, source=Broken())
    await app.run_job("reconcile_window")  # does not raise
    failed = [e for e in log_entries if e["event"] == "creditmon.job_failed"]
    assert (
        failed and failed[0]["job"] == "reconcile_window" and failed[0]["error"] == "RuntimeError"
    )
    assert "ABCDEFGHIJ" not in str(failed)


def test_a_key_without_a_workspace_is_refused():
    import pytest

    with pytest.raises(ValueError):
        settings("sk-ant-admin-test-FAKE", workspace=None)


def test_the_key_is_never_shown_by_the_settings_repr():
    assert "FAKEKEY" not in repr(settings("sk-ant-admin-test-FAKEKEY"))


async def test_creditmon_role_can_do_every_statement_it_needs(db, bus, budget, migrator):
    """The jobs run as the credit monitor's own role, with the production cycle function."""
    from datetime import timedelta

    from tars.creditmon.thresholds import check_cycle_boundary, check_thresholds
    from tars.ops.admin import apply_budget_config

    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    env = {
        "TARS_CYCLE_START_AT": (today - timedelta(days=10)).isoformat(),
        "TARS_CYCLE_END_AT": (today + timedelta(days=20)).isoformat(),
        "TARS_CYCLE_START_DAY": "5",
    }
    await apply_budget_config(migrator, budget, env)
    assert await check_cycle_boundary(db, bus) is False  # the cycle has not ended
    assert await check_thresholds(db, budget, datetime.now(UTC), bus) == []
    assert await Ledger(db, budget, bus).sweep_orphans() == 0
    assert await alerts(db) == []


KEY = "sk-ant-admin-test-FAKEKEY"


class FailingSource(FakeSource):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def daily_costs(self, start, end_exclusive):
        raise self.error


async def test_a_failing_reconciliation_logs_each_run_and_alerts_once_a_day(
    db, bus, budget, log_entries
):
    from tars.creditmon.usage_source import UsageSourceError
    from tests.creditmon.conftest import last_alert

    error = UsageSourceError("the provider refused the request (HTTP 401)")
    now = [datetime(2031, 3, 10, 6, tzinfo=UTC)]
    app = app_for(settings(KEY), db, bus, budget, clock=lambda: now[0], source=FailingSource(error))
    for _ in range(3):
        await app.run_job("reconcile_window")
        now[0] += timedelta(hours=6)
    failed = [e for e in log_entries if e["event"] == "creditmon.job_failed"]
    assert len(failed) == 3
    assert all(e["error"] == "UsageSourceError" and "HTTP 401" in e["message"] for e in failed)
    assert KEY not in str(log_entries) and "x-api-key" not in str(log_entries)
    assert await alert_kinds(db) == ["reconciliation_unavailable"]
    kind, payload = await last_alert(db)
    assert payload["reason"] == "provider_error" and "HTTP 401" in payload["detail"]
    now[0] += timedelta(hours=24)
    await app.run_job("reconcile_window")
    assert len(await alert_kinds(db)) == 2


async def test_a_missing_key_and_a_failing_provider_are_told_apart(db, bus, budget):
    from tars.creditmon.usage_source import UsageSourceError
    from tests.creditmon.conftest import last_alert

    quiet = app_for(settings(None), db, bus, budget)
    await quiet.announce_start()
    assert (await last_alert(db))[1]["reason"] == "no_admin_key"
    failing = app_for(
        settings(KEY), db, bus, budget, source=FailingSource(UsageSourceError("bad shape"))
    )
    await failing.run_job("reconcile_window")
    assert (await last_alert(db))[1]["reason"] == "provider_error"
    assert len(await alert_kinds(db)) == 2


async def test_a_stuck_read_hits_the_deadline_and_the_next_run_still_executes(
    db, bus, budget, log_entries
):
    import asyncio

    from tests.creditmon.conftest import D

    class Stuck(FakeSource):
        stuck = True

        async def daily_costs(self, start, end_exclusive):
            if self.stuck:
                await asyncio.sleep(3600)
            return await super().daily_costs(start, end_exclusive)

    source = Stuck()
    source.report(day=D, provider_usd="1.00")
    app = build_creditmon(
        settings(KEY),
        db=db,
        bus=bus,
        budget=budget,
        ledger=Ledger(db, budget, bus),
        source=source,
        clock=lambda: datetime(2031, 3, 15, 12, tzinfo=UTC),
        reconcile_deadline=timedelta(seconds=1),
    )
    await asyncio.wait_for(app.run_job("reconcile_window"), timeout=5)
    failed = [e for e in log_entries if e["event"] == "creditmon.job_failed"]
    assert failed and failed[0]["error"] == "TimeoutError" and "deadline" in failed[0]["message"]
    assert (await alerts(db))[-1]["reason"] == "deadline_exceeded"
    assert await count(db, "usage_reconciliations") == 0
    source.stuck = False
    await app.run_job("reconcile_window")
    assert await count(db, "usage_reconciliations") == 1


async def test_a_failing_threshold_or_boundary_job_alerts_once_a_day_naming_the_job(
    db, bus, budget
):
    """Nothing is seeded, so both jobs fail on every run (there is no current cycle)."""
    now = [datetime(2031, 3, 10, 6, tzinfo=UTC)]
    app = app_for(settings(None), db, bus, budget, clock=lambda: now[0])
    for _ in range(3):
        await app.run_job("check_thresholds")
        await app.run_job("check_cycle_boundary")
        now[0] += timedelta(hours=6)
    failed = [a for a in await alerts(db) if a["kind"] == "creditmon_job_failed"]
    assert sorted(a["job"] for a in failed) == ["check_cycle_boundary", "check_thresholds"]
    assert all(a["detail"] == "NoCurrentCycle" for a in failed)
    now[0] += timedelta(hours=24)
    await app.run_job("check_thresholds")
    assert len([a for a in await alerts(db) if a["kind"] == "creditmon_job_failed"]) == 3
