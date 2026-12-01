import hashlib
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.trace import Tracer
from redis.asyncio import Redis

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.runs import RunRecorder
from tars.ledger.budget import BudgetConfig
from tars.ops.admin import apply_budget_config
from tars.readapi.app import create_app
from tars.readapi.stream import bus_listener
from tests.db.helpers import execute
from tests.ledger.helpers import FIRST, load_test_budget

TOKEN = "tars_ct_test_FAKE_readapi_client"
OTHER_TOKEN = "tars_ct_test_FAKE_other_client"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@pytest.fixture
def client_tokens() -> dict[str, str]:
    return {"cli": token_hash(TOKEN)}


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def readapi_db(db_as: Callable[[str], Database]) -> Database:
    return db_as("tars_readapi")


@pytest.fixture
def listener(redis: Redis, readapi_db: Database):
    return bus_listener(EventBus(redis, readapi_db), readapi_db)


@pytest.fixture
def app(readapi_db: Database, listener, client_tokens: dict[str, str]) -> FastAPI:
    # a short catch-up interval so tests that rely on it do not wait long
    return create_app(readapi_db, listener, client_tokens, catchup_s=0.1)


@pytest.fixture
async def client(app: FastAPI, auth: dict[str, str]) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=auth) as c:
        yield c


@pytest.fixture
def recorder(db: Database, bus: EventBus, tracer: Tracer) -> RunRecorder:
    return RunRecorder(db, bus, tracer=tracer)


@pytest.fixture
def migrator(db_as: Callable[[str], Database]) -> Database:
    return db_as("tars_migrator")


@pytest.fixture
def budget(tmp_path: Path) -> BudgetConfig:
    return load_test_budget(tmp_path)


@pytest.fixture
async def seeded_cycle(migrator: Database, budget: BudgetConfig) -> None:
    """The first fictitious cycle (2031-03-02 to 2031-04-05), confirmed, with its lines."""
    await apply_budget_config(migrator, budget, FIRST)


@pytest.fixture
async def seeded_pending_cycle(migrator: Database, seeded_cycle: None) -> None:
    """The same, after the first cycle ended without confirmation: one proposal pending."""
    await execute(
        migrator, "SELECT tars_ensure_cycle_at(:n)", n=datetime(2031, 4, 5, 0, 0, 1, tzinfo=UTC)
    )


RUN_A = UUID("00000000-0000-4000-8000-0000000000a1")
RUN_B = UUID("00000000-0000-4000-8000-0000000000b2")
EXPERIMENT = UUID("00000000-0000-4000-8000-0000000000e1")
TASK = UUID("00000000-0000-4000-8000-0000000000f1")


@pytest.fixture
async def seeded(migrator: Database, seeded_cycle: None) -> None:
    """One row or more in every table the read API serves (fictitious data)."""
    t1 = datetime(2031, 3, 10, 12, 0, tzinfo=UTC)
    t2 = datetime(2031, 3, 11, 9, 30, tzinfo=UTC)
    await execute(
        migrator,
        "INSERT INTO runs(id, agent, kind, subject_ref, status, started_at, ended_at, total_usd)"
        " VALUES (:a, 'autopilot', 'report', 'ticket-1', 'succeeded', :t1, :t2, 1.234500),"
        " (:b, 'triage', 'report', 'ticket-2', 'running', :t2, NULL, 0)",
        a=RUN_A,
        b=RUN_B,
        t1=t1,
        t2=t2,
    )
    await execute(
        migrator,
        "INSERT INTO run_stages(run_id, stage, status, started_at, ended_at, trace_id) VALUES"
        " (:a, 'fetch', 'succeeded', :t1, :t2, :tr), (:a, 'draft', 'failed', :t2, :t2, :tr)",
        a=RUN_A,
        t1=t1,
        t2=t2,
        tr="a" * 32,
    )
    await execute(
        migrator,
        "INSERT INTO llm_calls(run_id, purpose, provider, model, tokens_in, tokens_out, usd,"
        " price_version, trace_id, status, created_at) VALUES"
        " (:a, 'autopilot.draft', 'anthropic', 'm1', 100, 20, 0.500000, 'p1', :tr, 'ok', :t1),"
        " (:a, 'autopilot.review', 'anthropic', 'm1', 10, 2, 0.050000, 'p1', :tr, 'ok', :t2)",
        a=RUN_A,
        t1=t1,
        t2=t2,
        tr="b" * 32,
    )
    await execute(
        migrator,
        "INSERT INTO config_snapshots(hash, prompt_hashes, models, harness_flags, code_commit,"
        " dataset_version) VALUES ('cfg1', '{}', '{}', '{}', 'abc', 'd1')",
    )
    await execute(
        migrator,
        "INSERT INTO experiments(id, hypothesis, variable, config_hash, dataset_version,"
        " started_at, usd) VALUES (:e, 'cheaper is as good', 'model', 'cfg1', 'd1', :t1, 2.5)",
        e=EXPERIMENT,
        t1=t1,
    )
    await execute(
        migrator,
        "INSERT INTO eval_tasks(id, suite, version, source_ref, inputs, oracle_ref)"
        " VALUES (:t, 'suite', 'v1', 'ref', '{}', 'oracle')",
        t=TASK,
    )
    await execute(
        migrator,
        "INSERT INTO eval_results(experiment_id, task_id, attempt, outcome, usd, trace_id)"
        " VALUES (:e, :t, 1, CAST('{\"passed\": true}' AS jsonb), 0.25, :tr)",
        e=EXPERIMENT,
        t=TASK,
        tr="c" * 32,
    )
    await execute(
        migrator,
        "INSERT INTO approvals(id, action, tier, subject, status, requested_by, created_at)"
        " VALUES (:i, 'open_pr', 'standard', 'ticket-1', 'pending', 'autopilot', :t1),"
        " (:j, 'open_pr', 'standard', 'ticket-2', 'granted', 'autopilot', :t2)",
        i=uuid4(),
        j=uuid4(),
        t1=t1,
        t2=t2,
    )
