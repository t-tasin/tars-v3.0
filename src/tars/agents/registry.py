"""The agent wiring layer: `AGENTS` lists the agent classes, and `Dispatcher` turns agent
instances into bus and scheduler plumbing.

Event-type filtering lives here, in one place: the bus has no server-side filtering, so
the `Dispatcher` matches `event.type` against each agent's `subscribed_event_types` before
calling `handle`.
"""

from __future__ import annotations

from collections.abc import Iterable

from tars.agents.base import BaseAgent
from tars.core.bus import EventBus
from tars.core.events import Event
from tars.core.logging import get_logger
from tars.core.scheduler import CronRegistry

log = get_logger(__name__)

# Each agent package registers its class here.
AGENTS: list[type[BaseAgent]] = []


class Dispatcher:
    """Routes events and cron ticks to agent instances and publishes what they return.

    It takes constructed instances, not the `AGENTS` classes: concrete agents need
    dependencies that only the process building the dispatcher knows about.
    """

    def __init__(self, agents: Iterable[BaseAgent], bus: EventBus) -> None:
        self._agents = list(agents)
        self._bus = bus

    async def _publish_all(self, events: Iterable[Event]) -> None:
        for event in events:
            await self._bus.publish(event)

    async def dispatch_one(self, event: Event) -> None:
        """Run every agent subscribed to `event.type` and publish what each returns.

        One agent's failure is logged and does not stop the others.
        """
        matching = [a for a in self._agents if event.type in a.subscribed_event_types]
        for agent in matching:
            try:
                results = await agent.handle(event)
            except Exception:
                log.exception("agent.handle_failed", agent=agent.name, event_type=event.type)
                continue
            await self._publish_all(results)

    async def run(self) -> None:
        """Consume the bus forever, dispatching each event as it arrives.

        Agent-returned events are re-published through the same bus, so multi-hop chains
        need no extra glue. One bad event becomes a log line, not a dead dispatcher.
        """
        async for _seq, event in self._bus.listen():
            try:
                await self.dispatch_one(event)
            except Exception:
                log.exception("dispatcher.dispatch_failed", event_type=event.type)

    def register_cron_jobs(self, cron_registry: CronRegistry) -> None:
        """Register every agent's `cron_schedule` (if set) onto `cron_registry`."""
        for agent in self._agents:
            if agent.cron_schedule is None:
                continue

            async def _run(agent: BaseAgent = agent) -> None:
                try:
                    results = await agent.run_scheduled()
                except Exception:
                    log.exception("agent.run_scheduled_failed", agent=agent.name)
                    return
                await self._publish_all(results)

            cron_registry.register(agent.name, _run, **agent.cron_schedule)
