"""What one call is about, and the tasks the gateway keeps running past a cancellation."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from tars.gateway.config import AliasTarget
from tars.gateway.providers.base import Provider


@dataclass(frozen=True)
class CallContext:
    """What one call or embedding is about, fixed for all of its attempts."""

    target: AliasTarget
    provider: Provider
    line: str
    trace_id: str
    purpose: str
    run_id: UUID | None
    alias: str
    prompt_hash: str | None = None
    escalated_from: UUID | None = None
    allow_upper_tier: bool = False
    service: str | None = None


class Tasks:
    """Tasks the gateway tracks so that `aclose` can wait for them."""

    def __init__(self) -> None:
        self._running: set[asyncio.Task[Any]] = set()

    def spawn[T](self, coro: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Run `coro` as a task that a caller's cancellation does not reach."""
        task = asyncio.get_running_loop().create_task(coro)
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return task

    async def wait(self) -> None:
        """Wait until every tracked task is done, including tasks started meanwhile. If this
        wait is cancelled, the tasks keep running (they are shielded) and the cancellation is
        raised."""
        while self._running:
            await asyncio.shield(asyncio.gather(*list(self._running), return_exceptions=True))
