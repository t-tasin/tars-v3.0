"""The read API: HTTP views over the platform's state, and the live event stream.

Everything here only reads. The process connects as the read-only database role, so even a
bug cannot write; every payload is redacted again on the way out; every route needs a bearer
client token.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from tars.core.db import Database
from tars.core.logging import get_logger
from tars.ledger.errors import NoCurrentCycle
from tars.ledger.reservations import current_cycle_in
from tars.ledger.spend import cycle_spend_in
from tars.readapi.encode import json_response
from tars.readapi.metrics import NoDayColumn, UnknownMetric, read_metric
from tars.readapi.stream import (
    LISTENER_RETRY_S,
    MAX_STREAM_LIFETIME_S,
    MAX_STREAMS,
    MAX_STREAMS_PER_CLIENT,
    RETRY_AFTER_S,
    BusListener,
    Slot,
    StreamHub,
    TooManyStreams,
    event_stream,
    tail_seq,
)

log = get_logger(__name__)

DEFAULT_HOST = "127.0.0.1"

_LAST_EVENT_ID = re.compile(r"[0-9]{1,18}")

RUN_COLUMNS = "id, agent, kind, subject_ref, status, started_at, ended_at, total_usd, config_hash"
STAGE_COLUMNS = "id, run_id, stage, status, started_at, ended_at, stop_reason, trace_id"
CALL_COLUMNS = (
    "id, run_id, purpose, provider, model, alias, tokens_in, tokens_out, cache_write,"
    " cache_write_1h, cache_read, batch, usd, price_version, price_tier, latency_ms, ttft_ms,"
    " tokens_per_second, prompt_hash, trace_id, status, reservation_id, escalated_from,"
    " budget_line, created_at"
)
EXPERIMENT_COLUMNS = (
    "id, hypothesis, variable, config_hash, dataset_version, started_at, ended_at, usd, summary"
)
RESULT_COLUMNS = "experiment_id, task_id, attempt, outcome, usd, trace_id, run_id"
APPROVAL_COLUMNS = (
    "id, action, tier, subject, status, expires_at, decided_at, decided_by, run_id,"
    " requested_by, created_at"
)

Limit = Annotated[int, Query(ge=1, le=5000)]
Offset = Annotated[int, Query(ge=0, le=10_000_000)]


@asynccontextmanager
async def read_snapshot(db: Database) -> AsyncIterator[AsyncSession]:
    """One read-only transaction on a single snapshot: every statement sees the database as
    it was when the first one ran, and none can write."""
    async with db.session() as session:
        await session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        yield session


class GuardedStream(StreamingResponse):
    """A streaming response that gives its stream slot back however it ends: finished,
    cancelled before the body started, or cancelled while sending. It also closes the body
    iterator, so the stream's own cleanup does not wait for garbage collection."""

    def __init__(self, content: AsyncIterator[str], slot: Slot, **kwargs: object) -> None:
        super().__init__(content, **kwargs)  # type: ignore[arg-type]
        self._slot = slot

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._slot.release()
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                with contextlib.suppress(Exception):
                    await close()


_STATUS_CODES = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed"}
_GENERIC = {"Not Found", "Method Not Allowed", "Unauthorized"}


async def _rows(db: Database, sql: str, **params: Any) -> list[dict[str, Any]]:
    async with db.session() as session:
        result = await session.execute(text(sql), params)
        return [dict(row) for row in result.mappings()]


def _client_for(token: str, client_tokens: Mapping[str, str]) -> str | None:
    """The client whose stored SHA-256 matches the token. Every entry is compared, so the
    time taken does not say which one was close."""
    digest = hashlib.sha256(token.encode()).hexdigest()
    found = None
    for client, stored in client_tokens.items():
        if hmac.compare_digest(digest.encode(), stored.lower().encode()):
            found = client
    return found


def create_app(
    db: Database,
    bus_listener: BusListener,
    client_tokens: Mapping[str, str],
    *,
    heartbeat_s: float = 15.0,
    catchup_s: float = 5.0,
    page_size: int = 500,
    max_streams: int = MAX_STREAMS,
    max_streams_per_client: int = MAX_STREAMS_PER_CLIENT,
    max_stream_s: float = MAX_STREAM_LIFETIME_S,
    stream_clock: Callable[[], float] = time.monotonic,
    listener_retry_s: float = LISTENER_RETRY_S,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> FastAPI:
    """`client_tokens` maps a client name to the SHA-256 (hex) of its bearer token, never the
    token itself. `bus_listener` yields one item per live wake-up (the items are ignored)."""
    app = FastAPI(
        title="TARS read API",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )
    app.state.db = db
    app.state.client_tokens = dict(client_tokens)
    app.state.heartbeat_s = heartbeat_s
    hub = StreamHub(
        bus_listener,
        max_streams=max_streams,
        max_per_client=max_streams_per_client,
        retry_s=listener_retry_s,
    )
    app.state.hub = hub

    # Error bodies are fixed codes and parameter names. They never repeat what the client sent.
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> Response:
        parameters = [
            {
                "in": str(err["loc"][0]) if err["loc"] else "request",
                "name": str(err["loc"][1]) if len(err["loc"]) > 1 else "",
                "code": str(err["type"]),
            }
            for err in exc.errors()
        ]
        return json_response({"error": "invalid_request", "parameters": parameters}, 422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        code = _STATUS_CODES.get(exc.status_code) if exc.detail in _GENERIC else str(exc.detail)
        response = json_response({"error": code or "error"}, exc.status_code)
        for key, value in (exc.headers or {}).items():
            response.headers[key] = value
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> Response:
        log.error("readapi.unhandled_error", error=type(exc).__name__)
        return json_response({"error": "internal_error"}, 500)

    def authenticate(request: Request) -> str:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        client = (
            _client_for(token.strip(), app.state.client_tokens)
            if scheme.lower() == "bearer"
            else None
        )
        if client is None:
            raise HTTPException(
                401, "invalid or missing bearer token", {"WWW-Authenticate": "Bearer"}
            )
        return client

    router = APIRouter(prefix="/v1", dependencies=[Depends(authenticate)])

    @router.get("/runs")
    async def list_runs(
        agent: str | None = None, status: str | None = None, limit: Limit = 50
    ) -> Response:
        rows = await _rows(
            db,
            f"SELECT {RUN_COLUMNS} FROM runs WHERE (CAST(:agent AS text) IS NULL OR agent = :agent)"
            " AND (CAST(:status AS text) IS NULL OR status = :status)"
            " ORDER BY started_at DESC, id LIMIT :limit",
            agent=agent,
            status=status,
            limit=limit,
        )
        return json_response({"items": rows})

    @router.get("/runs/{run_id}")
    async def get_run(run_id: UUID) -> Response:
        rows = await _rows(db, f"SELECT {RUN_COLUMNS} FROM runs WHERE id = :id", id=run_id)
        if not rows:
            raise HTTPException(404, "no such run")
        return json_response(rows[0])

    @router.get("/runs/{run_id}/stages")
    async def get_stages(run_id: UUID, limit: Limit = 500, offset: Offset = 0) -> Response:
        if not await _rows(db, "SELECT 1 FROM runs WHERE id = :id", id=run_id):
            raise HTTPException(404, "no such run")
        rows = await _rows(
            db,
            f"SELECT {STAGE_COLUMNS} FROM run_stages WHERE run_id = :id"
            " ORDER BY started_at, id LIMIT :limit OFFSET :offset",
            id=run_id,
            limit=limit,
            offset=offset,
        )
        return json_response({"items": rows})

    @router.get("/costs/calls")
    async def list_calls(
        run_id: UUID | None = None, since: datetime | None = None, limit: Limit = 500
    ) -> Response:
        if since is not None and since.tzinfo is None:
            raise HTTPException(422, "since must carry a UTC offset")
        rows = await _rows(
            db,
            f"SELECT {CALL_COLUMNS} FROM llm_calls"
            " WHERE (CAST(:run_id AS uuid) IS NULL OR run_id = :run_id)"
            " AND (CAST(:since AS timestamptz) IS NULL OR created_at >= :since)"
            " ORDER BY created_at, id LIMIT :limit",
            run_id=run_id,
            since=since,
            limit=limit,
        )
        return json_response({"items": rows})

    @router.get("/budgets/current")
    async def budgets_current() -> Response:
        async with read_snapshot(db) as session:
            try:
                view = await current_cycle_in(session)
            except NoCurrentCycle:
                raise HTTPException(404, "no billing cycle has been set up") from None
            start = view.charging.start
            cycle = (
                (
                    await session.execute(
                        text(
                            "SELECT credit_usd, hard_stop_usd, reserved_usd, spent_usd"
                            " FROM budget_cycles WHERE cycle_start = :s"
                        ),
                        {"s": start},
                    )
                )
                .mappings()
                .one()
            )
            line_rows = await session.execute(
                text(
                    "SELECT line, cap_usd, reserved_usd, spent_usd FROM budget_lines"
                    " WHERE cycle_start = :s ORDER BY line"
                ),
                {"s": start},
            )
            lines = [dict(r) for r in line_rows.mappings()]
            spend = await cycle_spend_in(session, start)
        pending = view.pending
        charging = {
            "cycle_start": start,
            "cycle_end": view.charging.end,
            "confirmed": view.charging.confirmed,
            **dict(cycle),
            "effective_spend_usd": spend.effective_usd,
            "ledger_usd": spend.ledger_usd,
            "provider_reconciled_usd": spend.provider_reconciled_usd,
            "open_reserved_usd": spend.open_reserved_usd,
            "lines": lines,
        }
        return json_response(
            {
                "charging": charging,
                "pending": None
                if pending is None
                else {"cycle_start": pending.start, "cycle_end": pending.end},
                # spend keeps counting against the old cycle until the owner confirms the next
                "charging_past_end": pending is not None or clock() >= view.charging.end,
            }
        )

    @router.get("/experiments")
    async def list_experiments(limit: Limit = 50) -> Response:
        rows = await _rows(
            db,
            f"SELECT {EXPERIMENT_COLUMNS} FROM experiments ORDER BY started_at DESC, id LIMIT :l",
            l=limit,
        )
        return json_response({"items": rows})

    @router.get("/experiments/{experiment_id}/results")
    async def experiment_results(
        experiment_id: UUID, limit: Limit = 500, offset: Offset = 0
    ) -> Response:
        if not await _rows(db, "SELECT 1 FROM experiments WHERE id = :id", id=experiment_id):
            raise HTTPException(404, "no such experiment")
        rows = await _rows(
            db,
            f"SELECT {RESULT_COLUMNS} FROM eval_results WHERE experiment_id = :id"
            " ORDER BY task_id, attempt LIMIT :limit OFFSET :offset",
            id=experiment_id,
            limit=limit,
            offset=offset,
        )
        return json_response({"items": rows})

    @router.get("/approvals")
    async def list_approvals(
        status: Literal["pending", "granted", "denied", "expired"] | None = None,
        limit: Limit = 200,
    ) -> Response:
        rows = await _rows(
            db,
            f"SELECT {APPROVAL_COLUMNS} FROM approvals"
            " WHERE (CAST(:status AS text) IS NULL OR status = :status)"
            " ORDER BY created_at DESC, id LIMIT :limit",
            status=status,
            limit=limit,
        )
        return json_response({"items": rows})

    @router.get("/control/state")
    async def control_state() -> Response:
        rows = await _rows(
            db,
            "SELECT key, value, changed_by_action, changed_at FROM control_state ORDER BY key",
        )
        return json_response({"items": rows})

    @router.get("/metrics/{name}")
    async def metric(
        name: str, day: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None
    ) -> Response:
        try:
            parsed = date.fromisoformat(day) if day is not None else None
        except ValueError:
            raise HTTPException(422, "day must be a calendar date, YYYY-MM-DD") from None
        try:
            rows = await read_metric(db, name, parsed)
        except UnknownMetric:
            raise HTTPException(404, "no such metric") from None
        except NoDayColumn:
            raise HTTPException(400, "this metric is not reported per day") from None
        return json_response({"name": name, "items": rows})

    @router.get("/stream")
    async def stream(
        request: Request,
        client: str = Depends(authenticate),  # noqa: B008
        run_id: UUID | None = None,
    ) -> StreamingResponse:
        raw = request.headers.get("last-event-id")
        after: int | None = None
        if raw is not None:
            if not _LAST_EVENT_ID.fullmatch(raw.strip()):
                raise HTTPException(400, "invalid_last_event_id")
            after = int(raw)
        try:
            slot = hub.reserve(client)
        except TooManyStreams as full:
            if full.per_client:
                raise HTTPException(429, "too_many_streams_for_client") from None
            raise HTTPException(
                503, "too_many_streams", {"Retry-After": str(RETRY_AFTER_S)}
            ) from None
        try:
            if after is not None and after > await tail_seq(db):
                raise HTTPException(409, "last_event_id_ahead_of_log")
        except BaseException:
            slot.release()
            raise
        return GuardedStream(
            event_stream(
                db,
                hub,
                slot,
                after=after,
                run_id=run_id,
                heartbeat_s=heartbeat_s,
                catchup_s=catchup_s,
                page_size=page_size,
                max_stream_s=max_stream_s,
                clock=stream_clock,
            ),
            slot,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/{rest:path}", include_in_schema=False)
    async def not_found(rest: str) -> Response:
        # Behind the token check: 401 without a token, a fixed 404 with one.
        raise HTTPException(404, "Not Found")

    app.include_router(router)
    return app


def serve(app: FastAPI, *, port: int, host: str = DEFAULT_HOST) -> None:
    """Run the app. The default bind address is loopback; a wider one must be chosen."""
    import uvicorn

    uvicorn.run(app, host=host, port=port)
