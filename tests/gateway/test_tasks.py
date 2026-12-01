"""The tasks the gateway keeps running past a cancellation."""

import asyncio

import pytest

from tars.gateway.context import Tasks


async def test_cancelling_the_wait_does_not_cancel_the_tasks_it_waits_for():
    tasks = Tasks()
    release = asyncio.Event()
    finished = []

    async def work():
        await release.wait()
        finished.append(True)

    tracked = tasks.spawn(work())
    waiter = asyncio.create_task(tasks.wait())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not tracked.cancelled()
    release.set()
    await tracked
    assert finished == [True]


async def test_the_wait_returns_once_every_task_is_done_including_ones_added_meanwhile():
    tasks = Tasks()
    order = []

    async def second():
        order.append("second")

    async def first():
        await asyncio.sleep(0)
        tasks.spawn(second())
        order.append("first")

    tasks.spawn(first())
    await tasks.wait()
    assert order == ["first", "second"]


async def test_a_failing_task_does_not_end_the_wait_early():
    tasks = Tasks()
    release = asyncio.Event()

    async def fails():
        raise RuntimeError("x")

    async def slow():
        await release.wait()

    failing = tasks.spawn(fails())
    slow_task = tasks.spawn(slow())
    waiter = asyncio.create_task(tasks.wait())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not waiter.done()
    release.set()
    await waiter
    assert slow_task.done() and isinstance(failing.exception(), RuntimeError)
