"""A streaming client for the read API that talks to the ASGI app directly.

`httpx.ASGITransport` buffers a whole response, which an endless event stream never finishes,
so this drives the application's ASGI interface itself: no socket, no network.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI


@dataclass
class SseEvent:
    id: str | None
    event: str | None
    data: dict[str, Any] | None

    @property
    def seq(self) -> int:
        assert self.data is not None
        return self.data["seq"]


@dataclass
class SseClient:
    app: FastAPI
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    query: str = ""
    status: int | None = None
    response_headers: dict[str, str] = field(default_factory=dict)
    comments: list[str] = field(default_factory=list)
    body: bytes = b""

    def __post_init__(self) -> None:
        self._events: asyncio.Queue[SseEvent] = asyncio.Queue()
        self._comment_added = asyncio.Event()
        self._started = asyncio.Event()
        self._disconnect = asyncio.Event()
        self._buffer = ""
        self._task: asyncio.Task[None] | None = None
        self._sent_request = False

    async def _receive(self) -> dict[str, Any]:
        if not self._sent_request:
            self._sent_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await self._disconnect.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.response_headers = {k.decode().lower(): v.decode() for k, v in message["headers"]}
            self._started.set()
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            self.body += chunk
            self._buffer += chunk.decode()
            while "\n\n" in self._buffer:
                block, self._buffer = self._buffer.split("\n\n", 1)
                self._parse(block)

    def _parse(self, block: str) -> None:
        fields: dict[str, str] = {}
        for line in block.split("\n"):
            if line.startswith(":"):
                self.comments.append(line[1:].strip())
                self._comment_added.set()
            elif ": " in line:
                key, value = line.split(": ", 1)
                fields[key] = value
        if "data" in fields or "event" in fields:
            data = json.loads(fields["data"]) if "data" in fields else None
            self._events.put_nowait(SseEvent(fields.get("id"), fields.get("event"), data))

    async def __aenter__(self) -> SseClient:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": self.path,
            "raw_path": self.path.encode(),
            "query_string": self.query.encode(),
            "headers": [(k.lower().encode(), v.encode()) for k, v in self.headers.items()],
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 50000),
        }
        self._task = asyncio.create_task(self.app(scope, self._receive, self._send))
        await asyncio.wait_for(self._started.wait(), 10)
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._disconnect.set()
        assert self._task is not None
        try:
            await asyncio.wait_for(self._task, 10)
        except TimeoutError:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def take(self, n: int, within: float = 10.0) -> list[SseEvent]:
        """The next `n` events (comments are not events), or TimeoutError."""
        return [await asyncio.wait_for(self._events.get(), within) for _ in range(n)]

    async def wait_comment(self, text: str, within: float = 10.0) -> None:
        async def seen() -> None:
            while text not in self.comments:
                self._comment_added.clear()
                await self._comment_added.wait()

        await asyncio.wait_for(seen(), within)

    def nothing_pending(self) -> bool:
        return self._events.empty()
