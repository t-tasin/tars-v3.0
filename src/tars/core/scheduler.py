"""A name-to-cron registry over APScheduler's asyncio scheduler."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from apscheduler.job import Job as APSchedulerJob
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from tars.core.logging import get_logger

log = get_logger(__name__)


class CronRegistry:
    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler()

    def register(
        self, name: str, func: Callable[[], Awaitable[None]], **cron_kwargs: object
    ) -> None:
        """Schedule `func` (a zero-argument async callable) on a cron trigger.

        `cron_kwargs` (for example `hour=6, minute=0`) go to APScheduler's cron trigger.
        """
        self._scheduler.add_job(func, trigger="cron", id=name, name=name, **cron_kwargs)
        log.info("scheduler.registered", job=name, **cron_kwargs)

    def get_jobs(self) -> list[APSchedulerJob]:
        return self._scheduler.get_jobs()

    def start(self) -> None:
        self._scheduler.start()

    def shutdown(self, *, wait: bool = True) -> None:
        self._scheduler.shutdown(wait=wait)
