"""`tars-admin`: operator commands that run on the host as the migrator role.

    tars-admin apply-budget-config <path>

reads the budget file and the cycle variables (`TARS_CYCLE_START_AT`, `TARS_CYCLE_END_AT`,
`TARS_CYCLE_START_DAY`) and the database address (`TARS_DATABASE_DSN`), records a new
budget configuration version and, only if no cycle exists yet, seeds the configured cycle
as confirmed with its lines. Once a cycle exists the start and end values are ignored.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from sqlalchemy import text

from tars.core.db import Database
from tars.core.errors import describe_error
from tars.ledger.budget import BudgetConfig, BudgetConfigError, load_budget_config
from tars.ledger.cycle import CycleBounds, CycleConfigError, load_cycle_config


@dataclass(frozen=True)
class ApplyResult:
    version: str
    charging: CycleBounds
    cycle_env_ignored: bool


def _money_json(values: Mapping[str, object]) -> str:
    """Money in a JSON column is kept as text, so no binary float is ever involved."""
    return json.dumps({k: str(v) for k, v in values.items()})


async def apply_budget_config(
    db: Database, budget: BudgetConfig, env: Mapping[str, str]
) -> ApplyResult:
    async with db.session() as s:
        await s.execute(text("LOCK TABLE budget_cycles, budget_config IN SHARE ROW EXCLUSIVE MODE"))
        existing = (await s.execute(text("SELECT count(*) FROM budget_cycles"))).scalar_one()
        seeding = existing == 0
        if seeding:
            cycle = load_cycle_config(env)
            start_day = cycle.start_day
        else:
            raw = env.get("TARS_CYCLE_START_DAY", "").strip()
            if not raw.isdigit() or not 1 <= int(raw) <= 31:
                raise CycleConfigError("TARS_CYCLE_START_DAY must be a whole number from 1 to 31")
            start_day = int(raw)

        taken = (
            await s.execute(
                text("SELECT count(*) FROM budget_config WHERE version = :v OR version LIKE :p"),
                {"v": budget.version, "p": f"{budget.version}+%"},
            )
        ).scalar_one()
        version = budget.version if taken == 0 else f"{budget.version}+{taken + 1}"
        caps = {
            agent: {"per_run_usd": c.per_run_usd, "per_day_usd": c.per_day_usd}
            for agent, c in budget.agent_caps.items()
        }
        await s.execute(
            text(
                "INSERT INTO budget_config(version, credit_usd, hard_stop_margin_usd, lines,"
                " agent_caps, thresholds, cycle_start_day) VALUES (:v, :c, :m,"
                " CAST(:lines AS jsonb), CAST(:caps AS jsonb), CAST(:th AS jsonb), :d)"
            ),
            {
                "v": version,
                "c": budget.credit_usd,
                "m": budget.hard_stop_margin_usd,
                "lines": _money_json(budget.lines),
                "caps": json.dumps(
                    {
                        a: {k: None if v is None else str(v) for k, v in c.items()}
                        for a, c in caps.items()
                    }
                ),
                "th": json.dumps([str(t) for t in budget.thresholds]),
                "d": start_day,
            },
        )
        if seeding:
            await s.execute(
                text(
                    "INSERT INTO budget_cycles(cycle_start, cycle_end, confirmed, config_version,"
                    " credit_usd, hard_stop_usd) VALUES (:s, :e, true, :v, :c, :h)"
                ),
                {
                    "s": cycle.start_at,
                    "e": cycle.end_at,
                    "v": version,
                    "c": budget.credit_usd,
                    "h": budget.hard_stop_usd,
                },
            )
            for line, cap in budget.lines.items():
                await s.execute(
                    text(
                        "INSERT INTO budget_lines(cycle_start, line, cap_usd) VALUES (:s, :l, :c)"
                    ),
                    {"s": cycle.start_at, "l": line, "c": cap},
                )
        row = (
            await s.execute(
                text(
                    "SELECT cycle_start, cycle_end FROM budget_cycles WHERE confirmed"
                    " ORDER BY cycle_start DESC LIMIT 1"
                )
            )
        ).one()
        await s.commit()
    ignored = not seeding and any(k in env for k in ("TARS_CYCLE_START_AT", "TARS_CYCLE_END_AT"))
    return ApplyResult(version, CycleBounds(row[0], row[1], True), ignored)


async def _apply(path: Path, env: Mapping[str, str], out: TextIO) -> None:
    budget = load_budget_config(path)
    db = Database(env["TARS_DATABASE_DSN"])
    try:
        result = await apply_budget_config(db, budget, env)
    finally:
        await db.dispose()
    if result.cycle_env_ignored:
        print("cycle env ignored: cycles already seeded; use tars confirm-cycle-end", file=out)
    print(f"budget config version: {result.version}", file=out)
    print(
        f"charging cycle: {result.charging.start.isoformat()} to {result.charging.end.isoformat()}",
        file=out,
    )


def main(argv: Sequence[str], env: Mapping[str, str], out: TextIO) -> int:
    parser = argparse.ArgumentParser(prog="tars-admin")
    commands = parser.add_subparsers(dest="command", required=True)
    apply = commands.add_parser("apply-budget-config", help="apply a budget file")
    apply.add_argument("path", type=Path)
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as exit_:
        return int(exit_.code or 0)
    if "TARS_DATABASE_DSN" not in env:
        print("TARS_DATABASE_DSN is not set", file=out)
        return 2
    try:
        asyncio.run(_apply(args.path, env, out))
    except (BudgetConfigError, CycleConfigError) as exc:
        print(f"refused: {exc}", file=out)
        return 1
    except Exception as exc:
        print(f"failed: {describe_error(exc)}", file=out)
        return 1
    return 0


def cli() -> None:
    sys.exit(main(sys.argv[1:], os.environ, sys.stdout))
