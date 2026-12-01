"""Helpers that wait for a condition under a timeout instead of sleeping a fixed time."""

import asyncio
from collections.abc import Awaitable, Callable

from redis.asyncio import Redis

from tars.core.bus import CHANNEL


async def wait_until(
    condition: Callable[[], bool | Awaitable[bool]],
    timeout_s: float = 10.0,
) -> None:
    """Poll `condition` until it is true; fail with TimeoutError after `timeout_s`."""

    async def poll() -> None:
        while True:
            result = condition()
            if isinstance(result, Awaitable):
                result = await result
            if result:
                return
            await asyncio.sleep(0.02)

    await asyncio.wait_for(poll(), timeout_s)


async def wait_for_subscriber(redis: Redis, channel: str = CHANNEL) -> None:
    """Wait until something is subscribed to the channel."""

    async def subscribed() -> bool:
        return (await redis.pubsub_numsub(channel))[0][1] > 0

    await wait_until(subscribed)


async def stop(task: asyncio.Task) -> None:
    """Cancel a background task and wait for it to finish."""
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
