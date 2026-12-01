"""Shared constants and helpers for the database tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import asyncpg
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from tars.core.db import Database

InsufficientPrivilege = asyncpg.exceptions.InsufficientPrivilegeError
CheckViolation = asyncpg.exceptions.CheckViolationError
RaiseException = asyncpg.exceptions.RaiseError

ALL_ROLES = [
    "tars_migrator",
    "tars_gateway",
    "tars_creditmon",
    "tars_notifier",
    "tars_control",
    "tars_readapi",
    "tars_pipeline",
    "tars_evals",
    "tars_backup",
    "tars_phoenix",
]
NON_CONTROL_ROLES = [r for r in ALL_ROLES if r not in ("tars_control", "tars_migrator")]

EXPECTED_TABLES = {
    "events",
    "jobs",
    "approvals",
    "runs",
    "run_stages",
    "llm_calls",
    "budget_config",
    "budget_cycles",
    "budget_lines",
    "budget_reservations",
    "budget_cap_raises",
    "provider_blocks",
    "usage_reconciliations",
    "notifications",
    "prompt_versions",
    "run_tokens",
    "config_snapshots",
    "experiments",
    "eval_tasks",
    "eval_results",
    "grounding_checks",
    "control_actions",
    "control_state",
}

T0 = datetime(2031, 3, 2, tzinfo=UTC)
T1 = datetime(2031, 4, 5, tzinfo=UTC)


def dt(value: str) -> datetime:
    """Parse an ISO timestamp such as '2031-04-05T00:00Z' into an aware datetime."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _unwrap(error: DBAPIError) -> BaseException:
    """The asyncpg exception behind a SQLAlchemy error."""
    orig: Any = error.orig
    return orig.__cause__ or orig


async def execute(db: Database, statement: str, **params: Any) -> list[tuple[Any, ...]]:
    """Run one statement in its own transaction and return its rows.

    Database errors are raised as the underlying asyncpg exception so tests can
    assert on the exact SQLSTATE class.
    """
    try:
        async with db.session() as session:
            if params:
                result = await session.execute(text(statement), params)
            else:  # raw: statements may contain ':' (JSON literals) that text() would bind
                result = await session.connection()
                result = await result.exec_driver_sql(statement)
            rows = [tuple(r) for r in result.fetchall()] if result.returns_rows else []
            await session.commit()
            return rows
    except DBAPIError as error:
        raise _unwrap(error) from error


async def call_fn(db: Database, name: str, *args: Any) -> list[tuple[Any, ...]]:
    placeholders = ", ".join(f":a{i}" for i in range(len(args)))
    return await execute(
        db, f"SELECT {name}({placeholders})", **{f"a{i}": v for i, v in enumerate(args)}
    )


async def seed_cycle(db: Database, start: datetime, end: datetime, confirmed: bool = True) -> None:
    await execute(
        db,
        "INSERT INTO budget_cycles(cycle_start, cycle_end, confirmed) VALUES (:s, :e, :c)",
        s=start,
        e=end,
        c=confirmed,
    )


async def seed_budget_config(db: Database, lines: str = '{"agents": 40, "evals": 10}') -> None:
    await execute(
        db,
        "INSERT INTO budget_config(version, credit_usd, hard_stop_margin_usd, lines, agent_caps,"
        " thresholds, cycle_start_day) VALUES ('v1', 100, 5, CAST(:lines AS jsonb), '{}', '[]', 5)",
        lines=lines,
    )
