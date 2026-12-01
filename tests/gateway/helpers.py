"""Builders and readers for the gateway tests: requests, results, rows."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import select, text

from tars.core.db import Database
from tars.core.models import LlmCallRow
from tars.gateway.config import AliasTarget, Usage
from tars.gateway.providers.base import ProviderResult
from tars.gateway.schemas import GatewayRequest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RUN = UUID("00000000-0000-4000-8000-0000000000b1")
LOCAL_URL = "http://127.0.0.1:8081"
EMBED_URL = "http://127.0.0.1:8082"

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": ["bug", "feature"]}},
    "required": ["category"],
    "additionalProperties": False,
}


def user(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def req(**over: Any) -> GatewayRequest:
    fields: dict[str, Any] = {
        "purpose": "core.smoke",
        "run_id": RUN,
        "alias": "fix-cheap",
        "messages": [user("hello")],
        "max_cost_usd": Decimal("0.5"),
        "max_tokens": 100,
    }
    fields.update(over)
    return GatewayRequest(**fields)


def result(
    text: str = "ok",
    *,
    tokens_in: int = 100,
    tokens_out: int = 50,
    tps: float | None = None,
    **usage: int,
) -> ProviderResult:
    return ProviderResult(
        text=text,
        usage=Usage(input_tokens=tokens_in, output_tokens=tokens_out, **usage),
        latency_ms=12,
        ttft_ms=None,
        tokens_per_second=tps,
        model="fake-model",
    )


def target(alias: str, provider: str, model: str, *, paid: bool, **over: Any) -> AliasTarget:
    fields: dict[str, Any] = {
        "alias": alias,
        "provider": provider,
        "model": model,
        "base_url": None,
        "enabled": True,
        "paid": paid,
        "passthrough_allowed": False,
        "params": {},
    }
    fields.update(over)
    return AliasTarget(**fields)


def load_json(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text())


def chat_payload(content: str, *, prompt: int = 30, completion: int = 8, tps: float = 41.5) -> Any:
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        "model": "local-test-model",
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        "timings": {"predicted_per_second": tps},
    }


class LocalServer:
    """An in-process stand-in for a llama.cpp server: no sockets are opened."""

    def __init__(self, content: str = '{"category":"bug"}') -> None:
        self.content = content
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json=load_json("llamacpp/embeddings.json"))
        return httpx.Response(200, json=chat_payload(self.content))

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler), trust_env=False)


async def llm_call(db: Database, call_id: UUID) -> LlmCallRow:
    async with db.session() as s:
        return (await s.execute(select(LlmCallRow).where(LlmCallRow.id == call_id))).scalar_one()


async def calls_for(db: Database, run_id: UUID) -> list[LlmCallRow]:
    async with db.session() as s:
        rows = await s.execute(
            select(LlmCallRow).where(LlmCallRow.run_id == run_id).order_by(LlmCallRow.created_at)
        )
        return list(rows.scalars())


async def all_calls(db: Database) -> list[LlmCallRow]:
    async with db.session() as s:
        rows = await s.execute(select(LlmCallRow).order_by(LlmCallRow.created_at))
        return list(rows.scalars())


async def reservations(
    db: Database, *states: str
) -> list[tuple[UUID, str, Decimal, Decimal | None]]:
    """(id, state, reserved_usd, settled_usd) of the reservations, optionally by state."""
    where = "WHERE state = ANY(:states)" if states else ""
    async with db.session() as s:
        rows = await s.execute(
            text(
                "SELECT id, state, reserved_usd, settled_usd FROM budget_reservations "
                + where
                + " ORDER BY created_at"
            ),
            {"states": list(states)} if states else {},
        )
        return [(r[0], r[1], Decimal(r[2]), None if r[3] is None else Decimal(r[3])) for r in rows]


async def reservation_for(db: Database, call_id: UUID) -> tuple[UUID, str, Decimal, Decimal | None]:
    row = await llm_call(db, call_id)
    found = [r for r in await reservations(db) if r[0] == row.reservation_id]
    assert len(found) == 1
    return found[0]


async def open_reservations(db: Database) -> list[tuple[UUID, str, Decimal, Decimal | None]]:
    return await reservations(db, "open", "orphaned")
