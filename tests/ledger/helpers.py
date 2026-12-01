"""Seeding and inspection helpers for the ledger tests (fictitious dates throughout)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from tars.core.db import Database
from tars.ledger.budget import BudgetConfig, load_budget_config
from tests.db.helpers import dt, execute

FIRST = {
    "TARS_CYCLE_START_AT": "2031-03-02T00:00:00+00:00",
    "TARS_CYCLE_END_AT": "2031-04-05T00:00:00+00:00",
    "TARS_CYCLE_START_DAY": "5",
}
FIRST_START = dt("2031-03-02T00:00Z")

BUDGET_YAML = """\
version: "2031-03"
credit_usd: 100
hard_stop_margin_usd: 3
thresholds: [0.5, 0.8]
lines:
  experiments: 15
  autopilot: 40
  agents: 45
purpose_lines:
  "core.": experiments
  "autopilot.": autopilot
  "triage.": agents
  "sandbox.passthrough": autopilot
agent_caps:
  autopilot: {per_run_usd: 2.00, per_day_usd: 5.00}
  sandbox: {per_run_usd: 2.00}
  triage: {per_day_usd: 1.00}
orphan_ttl_minutes: 15
"""

RUN = UUID("00000000-0000-4000-8000-0000000000a1")


def write_budget(directory: Path) -> Path:
    path = directory / "budget.yaml"
    path.write_text(BUDGET_YAML)
    return path


def load_test_budget(directory: Path) -> BudgetConfig:
    return load_budget_config(write_budget(directory))


async def one(db: Database, statement: str, **params: Any) -> tuple[Any, ...]:
    rows = await execute(db, statement, **params)
    assert len(rows) == 1, rows
    return rows[0]


async def count(db: Database, table: str, **where: Any) -> int:
    clause = " AND ".join(f"{k} = :{k}" for k in where) or "true"
    return (await one(db, f"SELECT count(*) FROM {table} WHERE {clause}", **where))[0]


async def cycle_row(db: Database, start: datetime):
    return await one(
        db,
        "SELECT cycle_start, cycle_end, confirmed, reserved_usd, spent_usd, hard_stop_usd,"
        " credit_usd FROM budget_cycles WHERE cycle_start = :s",
        s=start,
    )


async def line_row(db: Database, line: str, start: datetime = FIRST_START):
    return await one(
        db,
        "SELECT cap_usd, reserved_usd, spent_usd FROM budget_lines"
        " WHERE cycle_start = :s AND line = :l",
        s=start,
        l=line,
    )


async def reservation_row(db: Database, reservation_id: UUID):
    return await one(
        db,
        "SELECT state, reserved_usd, settled_usd, settled_at, cycle_start, line"
        " FROM budget_reservations WHERE id = :i",
        i=reservation_id,
    )


async def set_effective_spend(db: Database, amount: Decimal, at: datetime) -> None:
    """Make `amount` of settled spend appear on the 'agents' line of the first cycle,
    keeping the cycle and line spent figures in step with the reservation (migrator)."""
    await execute(
        db,
        "INSERT INTO budget_reservations(id, line, reserved_usd, settled_usd, state, cycle_start,"
        " agent, created_at, settled_at) VALUES (:i, 'agents', :a, :a, 'settled', :s, 'triage',"
        " :t, :t)",
        i=uuid4(),
        a=amount,
        s=FIRST_START,
        t=at,
    )
    await execute(
        db,
        "UPDATE budget_cycles SET spent_usd = spent_usd + :a WHERE cycle_start = :s",
        a=amount,
        s=FIRST_START,
    )
    await execute(
        db,
        "UPDATE budget_lines SET spent_usd = spent_usd + :a"
        " WHERE line='agents' AND cycle_start = :s",
        a=amount,
        s=FIRST_START,
    )


async def insert_reconciliation(
    db: Database, day: date, model: str, ledger_usd: str, provider_usd: str, workspace: str = "w1"
) -> None:
    await execute(
        db,
        "INSERT INTO usage_reconciliations(day, model, workspace_id, ledger_usd, provider_usd,"
        " delta) VALUES (:d, :m, :w, :l, :p, :x)",
        d=day,
        m=model,
        w=workspace,
        l=Decimal(ledger_usd),
        p=Decimal(provider_usd),
        x=Decimal(provider_usd) - Decimal(ledger_usd),
    )


def utc(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(UTC)


async def confirm_pending(db: Database, end_iso: str = "2031-05-05T00:00Z") -> None:
    """The owner confirms the pending proposal (as the migrator, which may call the function)."""
    start, *_ = await one(db, "SELECT cycle_start FROM budget_cycles WHERE NOT confirmed")
    action = uuid4()
    await execute(
        db,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (:a,'confirm_cycle_end','cycle','cli','cli:test',now(),'done')",
        a=action,
    )
    await execute(db, "SELECT tars_confirm_cycle(:s, :e, :a)", s=start, e=dt(end_iso), a=action)
