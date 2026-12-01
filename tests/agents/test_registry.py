import asyncio

import pytest

from tars.agents.base import BaseAgent
from tars.agents.registry import Dispatcher
from tars.core.bus import EventBus
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.scheduler import CronRegistry


class PingAgent(BaseAgent):
    name = "ping"
    subscribed_event_types = ["test.ping"]

    async def handle(self, event: Event) -> list[Event]:
        return [Event(type="test.pong", source=self.name, payload={})]


class BrokenAgent(BaseAgent):
    name = "broken"
    subscribed_event_types = ["test.ping"]

    async def handle(self, event: Event) -> list[Event]:
        raise RuntimeError("boom")


class BystanderAgent(BaseAgent):
    name = "bystander"
    subscribed_event_types = ["test.other"]

    async def handle(self, event: Event) -> list[Event]:
        return [Event(type="test.should_not_happen", source=self.name, payload={})]


class CronAgent(BaseAgent):
    name = "cron_agent"
    subscribed_event_types = []
    cron_schedule = {"year": 2999}

    async def handle(self, event: Event) -> list[Event]:
        raise NotImplementedError

    async def run_scheduled(self) -> list[Event]:
        return [Event(type="test.cron_ran", source=self.name, payload={})]


class BrokenCronAgent(BaseAgent):
    name = "broken_cron_agent"
    subscribed_event_types = []
    cron_schedule = {"year": 2999}

    async def handle(self, event: Event) -> list[Event]:
        raise NotImplementedError

    async def run_scheduled(self) -> list[Event]:
        raise RuntimeError("cron boom")


class UnscheduledCronAgent(BaseAgent):
    name = "unscheduled"
    cron_schedule = {"year": 2999}

    async def handle(self, event: Event) -> list[Event]:
        raise NotImplementedError


async def _types(db) -> list[str]:
    return [e.type for _, e in await events_after(db, after_seq=None)]


def test_base_agent_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        BaseAgent()  # type: ignore[abstract]


async def test_run_scheduled_default_fails_loudly_when_not_overridden():
    with pytest.raises(NotImplementedError, match="UnscheduledCronAgent"):
        await UnscheduledCronAgent().run_scheduled()


async def test_dispatch_one_routes_only_to_subscribed_agents(bus, db):
    dispatcher = Dispatcher([PingAgent(), BystanderAgent()], bus)

    await dispatcher.dispatch_one(Event(type="test.ping", source="tester", payload={}))

    assert await _types(db) == ["test.pong"]


async def test_one_agent_failure_does_not_block_another_agent(bus, db):
    # Both subscribe to "test.ping" and BrokenAgent always raises; PingAgent's result
    # must still be published.
    dispatcher = Dispatcher([BrokenAgent(), PingAgent()], bus)

    await dispatcher.dispatch_one(Event(type="test.ping", source="tester", payload={}))

    assert await _types(db) == ["test.pong"]


async def test_run_consumes_events_from_the_bus_and_publishes_replies(redis, db):
    dispatcher = Dispatcher([PingAgent()], EventBus(redis, db))
    task = asyncio.create_task(dispatcher.run())
    await asyncio.sleep(0.2)

    await EventBus(redis, db).publish(Event(type="test.ping", source="tester", payload={}))

    for _ in range(50):
        if "test.pong" in await _types(db):
            break
        await asyncio.sleep(0.1)
    task.cancel()
    assert await _types(db) == ["test.ping", "test.pong"]


async def test_register_cron_jobs_wires_run_scheduled_and_publishes_result(bus, db):
    cron_registry = CronRegistry()

    Dispatcher([CronAgent()], bus).register_cron_jobs(cron_registry)

    [job] = cron_registry.get_jobs()
    assert job.id == "cron_agent"
    # Call the registered callable directly rather than waiting on a real cron fire.
    await job.func()
    assert await _types(db) == ["test.cron_ran"]


async def test_register_cron_jobs_agent_without_schedule_is_not_registered(bus):
    cron_registry = CronRegistry()

    Dispatcher([PingAgent()], bus).register_cron_jobs(cron_registry)

    assert cron_registry.get_jobs() == []


async def test_cron_job_failure_is_swallowed_not_raised(bus, db):
    cron_registry = CronRegistry()
    Dispatcher([BrokenCronAgent()], bus).register_cron_jobs(cron_registry)

    await cron_registry.get_jobs()[0].func()  # must not raise despite run_scheduled failing

    assert await _types(db) == []


async def test_one_cron_agents_failure_does_not_block_a_sibling_agents_job(bus, db):
    cron_registry = CronRegistry()
    Dispatcher([BrokenCronAgent(), CronAgent()], bus).register_cron_jobs(cron_registry)

    jobs = {job.id: job for job in cron_registry.get_jobs()}
    assert set(jobs) == {"broken_cron_agent", "cron_agent"}
    await jobs["broken_cron_agent"].func()
    await jobs["cron_agent"].func()

    assert await _types(db) == ["test.cron_ran"]
