"""The credit monitor process (`tars-creditmon`).

Every minute: credit thresholds, the orphan sweep and the cycle-boundary check. Four times a
day: reconciliation against the provider, when an Admin key is configured. Without the key
the reconciliation job is not scheduled and the owner is told so once a day.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
from apscheduler.job import Job
from pydantic import SecretStr, model_validator
from redis.asyncio import Redis

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.logging import configure_logging, get_logger
from tars.core.scheduler import CronRegistry
from tars.core.settings import ServiceSettings
from tars.creditmon.alerts import raise_alert_daily
from tars.creditmon.reconcile import reconcile_window
from tars.creditmon.thresholds import check_cycle_boundary, check_thresholds
from tars.creditmon.usage_source import AnthropicAnalyticsSource, UsageSource, UsageSourceError
from tars.ledger.budget import BudgetConfig, load_budget_config
from tars.ledger.reservations import Ledger, utcnow

log = get_logger(__name__)

EVERY_MINUTE = {"second": 0}
RECONCILE_SCHEDULE = {"hour": "0,6,12,18", "minute": 30}
# One read may take a few minutes (the request limiter paces the pages); past this it is
# abandoned so that it cannot block the runs after it.
RECONCILE_DEADLINE = timedelta(minutes=15)


class CreditmonSettings(ServiceSettings):
    # Optional until the organisation exists and its Admin key has been created.
    anthropic_admin_key: SecretStr | None = None
    anthropic_workspace_id: str | None = None
    redis_url: SecretStr
    budget_path: Path = Path("config/budget.yaml")

    @model_validator(mode="after")
    def _workspace_goes_with_the_key(self) -> CreditmonSettings:
        if self.anthropic_admin_key is not None and not self.anthropic_workspace_id:
            raise ValueError("TARS_ANTHROPIC_WORKSPACE_ID is required with an Admin key")
        return self


class CreditmonApp:
    def __init__(
        self,
        *,
        registry: CronRegistry,
        runners: dict[str, Callable[[], Awaitable[None]]],
        reconcile_enabled: bool,
        announce: Callable[[], Awaitable[None]],
    ) -> None:
        self._registry = registry
        self._runners = runners
        self.reconcile_enabled = reconcile_enabled
        self._announce = announce

    def scheduled_jobs(self) -> list[str]:
        return [job.id for job in self._registry.get_jobs()]

    def job(self, name: str) -> Job:
        return next(j for j in self._registry.get_jobs() if j.id == name)

    async def run_job(self, name: str) -> None:
        await self._runners[name]()

    async def announce_start(self) -> None:
        await self._announce()

    def start(self) -> None:
        self._registry.start()

    def shutdown(self) -> None:
        self._registry.shutdown(wait=False)


def build_creditmon(
    settings: CreditmonSettings,
    *,
    db: Database,
    bus: EventBus,
    budget: BudgetConfig,
    ledger: Ledger,
    source: UsageSource | None = None,
    http: httpx.AsyncClient | None = None,
    clock: Callable[[], datetime] = utcnow,
    cycle_sql: Literal["server_now", "test_clock"] = "server_now",
    reconcile_deadline: timedelta = RECONCILE_DEADLINE,
) -> CreditmonApp:
    """Wire the jobs. `source` is the provider reader; when None and the settings hold an
    Admin key, the real reader is built on `http`."""
    if source is None and settings.anthropic_admin_key is not None:
        source = AnthropicAnalyticsSource(
            settings.anthropic_admin_key, http or httpx.AsyncClient(timeout=30)
        )
    workspace = settings.anthropic_workspace_id

    def guarded(
        name: str,
        work: Callable[[], Awaitable[object]],
        *,
        deadline: timedelta | None = None,
        on_failure: Callable[[Exception, str], Awaitable[None]] | None = None,
    ) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            try:
                if deadline is None:
                    await work()
                else:
                    async with asyncio.timeout(deadline.total_seconds()):
                        await work()
            except Exception as exc:  # one failed run must not stop the others
                message = _safe_message(exc, deadline)
                log.error(
                    "creditmon.job_failed", job=name, error=describe_error(exc), message=message
                )
                if on_failure is not None:
                    try:
                        await on_failure(exc, message)
                    except Exception as alert_exc:
                        log.error(
                            "creditmon.failure_alert_not_raised",
                            job=name,
                            error=describe_error(alert_exc),
                        )

        return run

    async def thresholds() -> object:
        return await check_thresholds(db, budget, clock(), bus)

    async def boundary() -> object:
        return await check_cycle_boundary(db, bus, cycle_sql=cycle_sql, clock=clock)

    async def reconcile() -> object:
        assert source is not None and workspace
        return await reconcile_window(db, source, clock(), bus, tars_workspace_id=workspace)

    async def unavailable() -> object:
        return await raise_alert_daily(
            db,
            bus,
            "reconciliation_unavailable",
            {"reason": "no_admin_key"},
            now=clock(),
            subject={"reason": "no_admin_key"},
        )

    async def reconcile_failed(exc: Exception, message: str) -> None:
        if isinstance(exc, TimeoutError):
            reason = "deadline_exceeded"
        elif isinstance(exc, UsageSourceError | httpx.HTTPError):
            reason = "provider_error"
        else:
            reason = "internal_error"
        await raise_alert_daily(
            db,
            bus,
            "reconciliation_unavailable",
            {"reason": reason, "detail": message or describe_error(exc)},
            now=clock(),
            subject={"reason": reason},
        )

    def job_failed(name: str) -> Callable[[Exception, str], Awaitable[None]]:
        async def alert(exc: Exception, message: str) -> None:
            await raise_alert_daily(
                db,
                bus,
                "creditmon_job_failed",
                {"job": name, "detail": message or describe_error(exc)},
                now=clock(),
                subject={"job": name},
            )

        return alert

    runners = {
        "check_thresholds": guarded(
            "check_thresholds", thresholds, on_failure=job_failed("check_thresholds")
        ),
        "sweep_orphans": guarded(
            "sweep_orphans", ledger.sweep_orphans, on_failure=job_failed("sweep_orphans")
        ),
        "check_cycle_boundary": guarded(
            "check_cycle_boundary", boundary, on_failure=job_failed("check_cycle_boundary")
        ),
    }
    registry = CronRegistry()
    for name in runners:
        registry.register(name, runners[name], **EVERY_MINUTE)
    if source is not None:
        runners["reconcile_window"] = guarded(
            "reconcile_window",
            reconcile,
            deadline=reconcile_deadline,
            on_failure=reconcile_failed,
        )
        registry.register("reconcile_window", runners["reconcile_window"], **RECONCILE_SCHEDULE)
    else:
        # Hourly, but the alert goes out only if none was raised in the last 24 hours.
        runners["reconciliation_unavailable"] = guarded("reconciliation_unavailable", unavailable)
        registry.register(
            "reconciliation_unavailable", runners["reconciliation_unavailable"], minute=5
        )

    async def announce() -> None:
        if source is None:
            log.warning("reconcile.disabled_no_admin_key")
            await runners["reconciliation_unavailable"]()
        else:
            log.info("reconcile.enabled")

    return CreditmonApp(
        registry=registry, runners=runners, reconcile_enabled=source is not None, announce=announce
    )


def _safe_message(exc: Exception, deadline: timedelta | None) -> str:
    """What may be logged about a failure besides its class. The reader's own errors are
    built from constants and a status code only, never from the request or the response."""
    if isinstance(exc, UsageSourceError):
        return str(exc)
    if isinstance(exc, TimeoutError) and deadline is not None:
        return f"the job's deadline of {deadline.total_seconds():.0f} seconds passed"
    return ""


async def run() -> None:
    configure_logging(json=True)
    settings = CreditmonSettings()  # type: ignore[call-arg]  # values come from the environment
    db = Database(settings.database_dsn.get_secret_value())
    redis = Redis.from_url(settings.redis_url.get_secret_value())
    bus = EventBus(redis, db)
    budget = load_budget_config(settings.budget_path)
    async with httpx.AsyncClient(timeout=30) as http:
        app = build_creditmon(
            settings, db=db, bus=bus, budget=budget, ledger=Ledger(db, budget, bus), http=http
        )
        app.start()
        try:
            await app.announce_start()
            await asyncio.Event().wait()
        finally:
            app.shutdown()
            await redis.aclose()
            await db.dispose()


def cli() -> None:
    asyncio.run(run())
