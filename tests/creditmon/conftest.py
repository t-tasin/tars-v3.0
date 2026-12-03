"""Fixtures for the credit monitor tests: its own database role, a fake provider, and seeded
fictitious cycles (the first cycle runs 2031-03-02 to 2031-04-05)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from redis.asyncio import Redis

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.creditmon.usage_source import ProviderCostReport, ProviderDailyCost
from tars.gateway.config import round_up_micro
from tars.ledger.budget import BudgetConfig, load_budget_config
from tars.ledger.recorder import LlmCallRecord, record_call
from tars.ops.admin import apply_budget_config
from tests.db.helpers import execute
from tests.ledger.helpers import BUDGET_YAML, FIRST, set_effective_spend

WS = "wrkspc_TEST_tars"
D = date(2031, 3, 10)
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"


def end_of(day: date) -> datetime:
    """The first instant after the given UTC day."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(days=1)


def settled_now(day: date) -> datetime:
    """A time at which the day is old enough to be judged (48 h after its end, plus a margin)."""
    return end_of(day) + timedelta(hours=49)


class FakeSource:
    """A provider report built by hand. Amounts are dollars; only the real source sees cents."""

    def __init__(self) -> None:
        self.rows: dict[tuple[date, str, str], Decimal] = {}
        self.negatives: dict[tuple[date, str, str], Decimal] = {}
        self.data_refreshed_at = datetime(2032, 1, 1, tzinfo=UTC)
        self.reads: list[tuple[date, date]] = []

    def report(
        self,
        *,
        day: date = D,
        model: str = HAIKU,
        provider_usd: str,
        workspace_id: str = WS,
        data_refreshed_at: datetime | None = None,
    ) -> None:
        amount = Decimal(provider_usd)
        if amount < 0:  # as the real source does: a negative line is reported apart
            self.negatives[(day, workspace_id, model)] = amount
        else:
            self.rows[(day, workspace_id, model)] = amount
        if data_refreshed_at is not None:
            self.data_refreshed_at = data_refreshed_at

    async def daily_costs(self, start: date, end_exclusive: date) -> ProviderCostReport:
        self.reads.append((start, end_exclusive))
        rows = [
            ProviderDailyCost(day, ws, model, usd)
            for (day, ws, model), usd in sorted(self.rows.items())
            if start <= day < end_exclusive
        ]
        negatives = [
            ProviderDailyCost(day, ws, model, usd)
            for (day, ws, model), usd in sorted(self.negatives.items())
            if start <= day < end_exclusive
        ]
        return ProviderCostReport(rows, self.data_refreshed_at, negatives)


@pytest.fixture
def fake_source() -> FakeSource:
    return FakeSource()


@pytest.fixture
def db(db_as: Callable[[str], Database]) -> Database:
    """The credit monitor's own database role: only what it may do in production."""
    return db_as("tars_creditmon")


@pytest.fixture
def bus(redis: Redis, db: Database) -> EventBus:
    return EventBus(redis, db)


@pytest.fixture
def budget(tmp_path: Path) -> BudgetConfig:
    path = tmp_path / "budget.yaml"
    path.write_text(BUDGET_YAML.replace("thresholds: [0.5, 0.8]", "thresholds: [0.5, 0.75, 0.9]"))
    return load_budget_config(path)


@pytest.fixture
async def seeded(migrator: Database, budget: BudgetConfig) -> None:
    await apply_budget_config(migrator, budget, FIRST)


async def ledger_usd(migrator: Database, day: date, model: str, usd: str) -> None:
    """One paid call on the given UTC day."""
    await record_call(
        migrator,
        LlmCallRecord(
            purpose="core.test",
            provider="anthropic",
            model=model,
            usd=round_up_micro(Decimal(usd)),
            price_version="test-prices",
            trace_id="0" * 32,
            status="ok",
            created_at=datetime(day.year, day.month, day.day, 12, tzinfo=UTC),
        ),
    )


async def alerts(db: Database) -> list[dict[str, Any]]:
    rows = await execute(db, "SELECT payload FROM events WHERE type = 'alert.raised' ORDER BY seq")
    return [r[0] for r in rows]


async def last_alert(db: Database) -> tuple[str, dict[str, Any]]:
    found = await alerts(db)
    assert found, "no alert.raised event"
    payload = dict(found[-1])
    return payload.pop("kind"), payload


async def last_alert_kind(db: Database) -> str:
    return (await last_alert(db))[0]


async def alert_kinds(db: Database) -> list[str]:
    return [a["kind"] for a in await alerts(db)]


async def reconciliation(db: Database, day: date, model: str, workspace: str = WS):
    rows = await execute(
        db,
        "SELECT ledger_usd, provider_usd, delta, delta_ratio, settled, revisions, alerted,"
        " data_refreshed_at FROM usage_reconciliations"
        " WHERE day = :d AND model = :m AND workspace_id = :w",
        d=day,
        m=model,
        w=workspace,
    )
    assert len(rows) == 1, rows
    return rows[0]


async def add_spend(migrator: Database, amount: Decimal, at: datetime) -> None:
    await set_effective_spend(migrator, amount, at)


async def seed_ended_cycle(migrator: Database, budget: BudgetConfig) -> None:
    """A confirmed cycle in real time that ended five days ago, so the database's own clock
    sees an ended cycle and proposes the next one."""
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    env = {
        "TARS_CYCLE_START_AT": (today - timedelta(days=40)).isoformat(),
        "TARS_CYCLE_END_AT": (today - timedelta(days=5)).isoformat(),
        "TARS_CYCLE_START_DAY": "5",
    }
    await apply_budget_config(migrator, budget, env)
