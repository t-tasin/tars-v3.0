"""The agent plugin contract. Every concrete agent subclasses `BaseAgent`;
`tars.agents.registry` is the only code that wires agents into the bus and the scheduler.

`handle` is a pure "given an event, decide what happens" function that returns the events
it wants published rather than publishing them itself. That keeps an agent testable with a
plain instance and no bus in sight; the `Dispatcher` is the one place that publishes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from tars.core.events import Event


class BaseAgent(ABC):
    #: Unique agent name; also the scheduler job id when `cron_schedule` is set.
    name: str

    #: Event types this agent reacts to via `handle`. Empty for cron-only agents.
    subscribed_event_types: list[str] = []

    #: Keyword arguments for `CronRegistry.register` (for example `{"hour": 6}`), or None
    #: if this agent only reacts to events.
    cron_schedule: dict[str, object] | None = None

    @abstractmethod
    async def handle(self, event: Event) -> list[Event]:
        """React to one subscribed event; return the new events to publish."""
        raise NotImplementedError

    async def run_scheduled(self) -> list[Event]:
        """Entry point for the cron trigger, called with no event.

        Separate from `handle` so that `handle` only ever sees real subscribed events.
        Cron agents override it; the default raises so a misconfigured agent (a schedule
        but no override) fails loudly instead of doing nothing on every tick.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares a cron_schedule but does not implement run_scheduled"
        )
