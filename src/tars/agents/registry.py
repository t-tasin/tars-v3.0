"""The agent wiring layer: `AGENTS` lists the agent classes, and `Dispatcher` turns agent
instances into bus and scheduler plumbing.

Event-type filtering lives here, in one place: the bus has no server-side filtering, so
the `Dispatcher` matches `event.type` against each agent's `subscribed_event_types` before
calling `handle`.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterable

from sqlalchemy import func, select

from tars.agents.base import BaseAgent
from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.logging import get_logger
from tars.core.models import EventRow
from tars.core.scheduler import CronRegistry

log = get_logger(__name__)

# Each agent package registers its class here.
AGENTS: list[type[BaseAgent]] = []


class Dispatcher:
    """Routes events and cron ticks to agent instances and publishes what they return.

    It takes constructed instances, not the `AGENTS` classes: concrete agents need
    dependencies that only the process building the dispatcher knows about.
    """

    def __init__(
        self,
        agents: Iterable[BaseAgent],
        bus: EventBus,
        db: Database,
        poll_interval_s: float = 5.0,
        resubscribe_delay_s: float = 1.0,
    ) -> None:
        self._agents = list(agents)
        self._bus = bus
        self._db = db
        self._poll_interval_s = poll_interval_s
        self._resubscribe_delay_s = resubscribe_delay_s
        #: Set once `run` has read its starting cursor; events persisted after that are seen.
        self.ready = asyncio.Event()

    async def _publish_all(self, events: Iterable[Event]) -> None:
        for event in events:
            await self._bus.publish(event)

    async def dispatch_one(self, event: Event) -> None:
        """Run every agent subscribed to `event.type` and publish what each returns.

        One agent's failure, in handling or in publishing its output, is logged and does
        not stop the others.
        """
        matching = [a for a in self._agents if event.type in a.subscribed_event_types]
        for agent in matching:
            try:
                results = await agent.handle(event)
                await self._publish_all(results)
            except Exception as exc:
                log.warning(
                    "agent.handle_failed",
                    agent=agent.name,
                    event_type=event.type,
                    error_type=describe_error(exc),
                )

    async def run(self) -> None:
        """Dispatch every event persisted from now on, in `seq` order, each exactly once.

        PostgreSQL is the source of truth. A cursor starts at the current maximum `seq`
        (history is not replayed) and advances only after an event is dispatched. Redis
        messages are wake-ups whose content is never read; a periodic poll also catches
        events persisted while Redis was down. Agent-returned events are re-published
        through the bus, so multi-hop chains need no extra glue.
        """
        while True:
            try:
                self._cursor = await self._current_max_seq()
                break
            except Exception as exc:
                log.warning("dispatcher.start_failed", error_type=describe_error(exc))
                await asyncio.sleep(self._resubscribe_delay_s)
        self.ready.set()
        wake = asyncio.Event()
        listener = asyncio.create_task(self._listen(wake))
        try:
            while True:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(wake.wait(), self._poll_interval_s)
                wake.clear()
                await self._catch_up()
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    async def _current_max_seq(self) -> int:
        async with self._db.session() as session:
            return (
                await session.execute(select(func.coalesce(func.max(EventRow.seq), 0)))
            ).scalar_one()

    async def _listen(self, wake: asyncio.Event) -> None:
        """Set `wake` on every Redis message; resubscribe after any failure."""
        while True:
            try:
                async for _ in self._bus.wakeups():
                    wake.set()
            except Exception as exc:
                log.warning("dispatcher.subscription_lost", error_type=describe_error(exc))
            await asyncio.sleep(self._resubscribe_delay_s)

    async def _catch_up(self) -> None:
        """Dispatch everything persisted after the cursor, then stop."""
        try:
            while batch := await events_after(self._db, after_seq=self._cursor):
                for seq, event in batch:
                    try:
                        await self.dispatch_one(event)
                    except Exception as exc:
                        log.warning(
                            "dispatcher.dispatch_failed",
                            event_type=event.type,
                            error_type=describe_error(exc),
                        )
                    self._cursor = seq
        except Exception as exc:
            log.warning("dispatcher.read_failed", error_type=describe_error(exc))

    def register_cron_jobs(self, cron_registry: CronRegistry) -> None:
        """Register every agent's `cron_schedule` (if set) onto `cron_registry`."""
        for agent in self._agents:
            if agent.cron_schedule is None:
                continue

            async def _run(agent: BaseAgent = agent) -> None:
                try:
                    results = await agent.run_scheduled()
                except Exception as exc:
                    log.warning(
                        "agent.run_scheduled_failed",
                        agent=agent.name,
                        error_type=describe_error(exc),
                    )
                    return
                await self._publish_all(results)

            cron_registry.register(agent.name, _run, **agent.cron_schedule)
