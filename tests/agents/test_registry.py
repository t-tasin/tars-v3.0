import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from tars.agents.base import BaseAgent
from tars.agents.registry import Dispatcher
from tars.core.bus import CHANNEL, EventBus
from tars.core.events import Event
from tars.core.events_query import events_after
from tars.core.scheduler import CronRegistry
from tests.waiting import stop, wait_for_subscriber, wait_until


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
    dispatcher = Dispatcher([PingAgent(), BystanderAgent()], bus, db)

    await dispatcher.dispatch_one(Event(type="test.ping", source="tester", payload={}))

    assert await _types(db) == ["test.pong"]


async def test_one_agent_failure_does_not_block_another_agent(bus, db):
    # Both subscribe to "test.ping" and BrokenAgent always raises; PingAgent's result
    # must still be published.
    dispatcher = Dispatcher([BrokenAgent(), PingAgent()], bus, db)

    await dispatcher.dispatch_one(Event(type="test.ping", source="tester", payload={}))

    assert await _types(db) == ["test.pong"]


class RecordingAgent(BaseAgent):
    name = "recorder"
    subscribed_event_types = ["test.ping"]

    def __init__(self) -> None:
        self.seen: list[Event] = []

    async def handle(self, event: Event) -> list[Event]:
        self.seen.append(event)
        return []


class FlakyRecordingAgent(RecordingAgent):
    """Raises on the first event, records the rest."""

    async def handle(self, event: Event) -> list[Event]:
        if not self.seen and not getattr(self, "failed", False):
            self.failed = True
            raise RuntimeError("sk-test-MARKER")
        return await super().handle(event)


def _ping(n: int = 0) -> Event:
    return Event(type="test.ping", source="tester", payload={"n": n})


@asynccontextmanager
async def running(dispatcher: Dispatcher, redis=None):
    task = asyncio.create_task(dispatcher.run())
    try:
        await asyncio.wait_for(dispatcher.ready.wait(), timeout=10)
        if redis is not None:
            await wait_for_subscriber(redis)
        yield
    finally:
        await stop(task)


async def test_run_dispatches_events_published_after_it_started(redis, db, bus):
    agent = RecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=60)

    async with running(dispatcher, redis):
        event = _ping()
        await bus.publish(event)
        await wait_until(lambda: len(agent.seen) == 1)

    assert agent.seen == [event]


async def test_run_does_not_replay_history(redis, db, bus):
    await bus.publish(_ping(0))
    agent = RecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=0.05)

    async with running(dispatcher, redis):
        later = _ping(1)
        await bus.publish(later)
        await wait_until(lambda: len(agent.seen) == 1)

    assert agent.seen == [later]


async def test_a_forged_redis_message_triggers_no_handler(redis, db, bus):
    agent = RecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=60)
    forged = _ping(666)

    async with running(dispatcher, redis):
        await redis.publish(
            CHANNEL, json.dumps({"seq": 10**6, "event": forged.model_dump(mode="json")})
        )
        real = _ping(1)
        await bus.publish(real)
        await wait_until(lambda: len(agent.seen) >= 1)

    assert agent.seen == [real]


async def test_an_event_persisted_while_redis_is_down_is_dispatched_by_the_poll(
    dead_redis, redis, db
):
    agent = RecordingAgent()
    dispatcher = Dispatcher(
        [agent], EventBus(dead_redis, db), db, poll_interval_s=0.05, resubscribe_delay_s=0.05
    )

    async with running(dispatcher):
        event = _ping()
        await EventBus(redis, db).publish(event)
        await wait_until(lambda: len(agent.seen) == 1)

    assert agent.seen == [event]


async def test_a_malformed_redis_message_does_not_stop_the_dispatcher(redis, db, bus):
    agent = RecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=60)

    async with running(dispatcher, redis):
        await redis.publish(CHANNEL, b"\xff not json {")
        await redis.publish(CHANNEL, json.dumps({"seq": "x", "event": 5}))
        real = _ping()
        await bus.publish(real)
        await wait_until(lambda: len(agent.seen) == 1)

    assert agent.seen == [real]


async def test_events_are_dispatched_once_each_in_sequence_order_when_wakeups_and_polls_overlap(
    redis, db, bus
):
    agent = RecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=0.01)

    async with running(dispatcher, redis):
        events = [_ping(n) for n in range(25)]
        for event in events:
            await bus.publish(event)
        last = _ping(99)
        await bus.publish(last)
        events.append(last)
        await wait_until(lambda: any(e.id == last.id for e in agent.seen))

    assert [e.id for e in agent.seen] == [e.id for e in events]


async def test_a_handler_failure_does_not_stop_later_events_or_leak_its_text(
    redis, db, bus, log_entries
):
    agent = FlakyRecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=0.05)

    async with running(dispatcher, redis):
        await bus.publish(_ping(0))
        later = _ping(1)
        await bus.publish(later)
        await wait_until(lambda: len(agent.seen) == 1)

    assert agent.seen == [later]
    assert "sk-test-MARKER" not in str(log_entries)
    assert any(e.get("error_type") == "RuntimeError" for e in log_entries)


async def test_register_cron_jobs_wires_run_scheduled_and_publishes_result(bus, db):
    cron_registry = CronRegistry()

    Dispatcher([CronAgent()], bus, db).register_cron_jobs(cron_registry)

    [job] = cron_registry.get_jobs()
    assert job.id == "cron_agent"
    # Call the registered callable directly rather than waiting on a real cron fire.
    await job.func()
    assert await _types(db) == ["test.cron_ran"]


async def test_register_cron_jobs_agent_without_schedule_is_not_registered(bus, db):
    cron_registry = CronRegistry()

    Dispatcher([PingAgent()], bus, db).register_cron_jobs(cron_registry)

    assert cron_registry.get_jobs() == []


async def test_cron_job_failure_is_swallowed_not_raised(bus, db):
    cron_registry = CronRegistry()
    Dispatcher([BrokenCronAgent()], bus, db).register_cron_jobs(cron_registry)

    await cron_registry.get_jobs()[0].func()  # must not raise despite run_scheduled failing

    assert await _types(db) == []


async def test_one_cron_agents_failure_does_not_block_a_sibling_agents_job(bus, db):
    cron_registry = CronRegistry()
    Dispatcher([BrokenCronAgent(), CronAgent()], bus, db).register_cron_jobs(cron_registry)

    jobs = {job.id: job for job in cron_registry.get_jobs()}
    assert set(jobs) == {"broken_cron_agent", "cron_agent"}
    await jobs["broken_cron_agent"].func()
    await jobs["cron_agent"].func()

    assert await _types(db) == ["test.cron_ran"]


class PublishingAgent(BaseAgent):
    name = "publisher"
    subscribed_event_types = ["test.ping"]

    async def handle(self, event: Event) -> list[Event]:
        return [Event(type="test.out", source=self.name, payload={})]


async def test_a_failure_publishing_one_agents_output_does_not_stop_the_next_agent(
    redis, db, bus, monkeypatch
):
    follower = RecordingAgent()
    dispatcher = Dispatcher([PublishingAgent(), follower], bus, db)
    real_publish = bus.publish

    async def refuse_outputs(event: Event) -> int:
        if event.type == "test.out":
            raise OSError("database went away")
        return await real_publish(event)

    monkeypatch.setattr(bus, "publish", refuse_outputs)

    await dispatcher.dispatch_one(_ping())

    assert len(follower.seen) == 1


async def test_a_database_error_reading_the_starting_cursor_is_retried(redis, db, bus, monkeypatch):
    agent = RecordingAgent()
    dispatcher = Dispatcher([agent], bus, db, poll_interval_s=0.05, resubscribe_delay_s=0.01)
    real = dispatcher._current_max_seq
    attempts = 0

    async def flaky() -> int:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise OSError("database went away")
        return await real()

    monkeypatch.setattr(dispatcher, "_current_max_seq", flaky)

    async with running(dispatcher, redis):
        event = _ping()
        await bus.publish(event)
        await wait_until(lambda: len(agent.seen) == 1)

    assert attempts == 3 and agent.seen == [event]
