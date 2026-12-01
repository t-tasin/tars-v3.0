import asyncio
import io
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from redis.asyncio import Redis

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.ledger.budget import BudgetConfig
from tars.ledger.reservations import Ledger
from tars.ops.admin import apply_budget_config, main
from tests.conftest import FakeClock
from tests.ledger.helpers import FIRST, load_test_budget


@pytest.fixture
def budget(tmp_path: Path) -> BudgetConfig:
    return load_test_budget(tmp_path)


@pytest.fixture
def migrator(db_as: Callable[[str], Database]) -> Database:
    return db_as("tars_migrator")


@pytest.fixture
async def seeded(migrator: Database, budget: BudgetConfig) -> None:
    """The first fictitious cycle, confirmed, with its lines, as `apply-budget-config` makes it."""
    await apply_budget_config(migrator, budget, FIRST)


@pytest.fixture
def ledger_factory(
    db_as: Callable[[str], Database],
    redis: Redis,
    budget: BudgetConfig,
    clock: FakeClock,
    migrator: Database,
    seeded: None,
) -> Callable[[], Ledger]:
    """Ledgers on their own gateway-role connection pools. Only the creation of a cycle goes
    through the migrator (`tars_ensure_cycle_at` is migrator-only); every reservation,
    settlement, release and sweep runs as the gateway role."""

    def make() -> Ledger:
        gateway = db_as("tars_gateway")
        return Ledger(
            gateway,
            budget,
            EventBus(redis, gateway),
            clock=clock,
            cycle_sql="test_clock",
            cycle_db=migrator,
        )

    return make


@pytest.fixture
def ledger(ledger_factory: Callable[[], Ledger]) -> Ledger:
    return ledger_factory()


@pytest.fixture
def empty_cycles_ledger(
    db_as: Callable[[str], Database],
    redis: Redis,
    budget: BudgetConfig,
    clock: FakeClock,
    migrator: Database,
) -> Ledger:
    gateway = db_as("tars_gateway")
    return Ledger(
        gateway,
        budget,
        EventBus(redis, gateway),
        clock=clock,
        cycle_sql="test_clock",
        cycle_db=migrator,
    )


@dataclass
class CliResult:
    exit_code: int
    stdout: str


@pytest.fixture
def admin_cli(
    migrated_db, tmp_path: Path, budget: BudgetConfig
) -> Callable[..., Awaitable[CliResult]]:
    """Run `tars-admin` as the migrator against the test database."""
    budget_file = tmp_path / "budget.yaml"
    assert budget_file.exists()

    async def run(*args: str, env: dict[str, str]) -> CliResult:
        out = io.StringIO()
        full_env = {"TARS_DATABASE_DSN": migrated_db.role_dsn("tars_migrator"), **env}
        argv = [*args[:1], str(budget_file), *args[1:]]
        code = await asyncio.to_thread(main, argv, full_env, out)
        return CliResult(code, out.getvalue())

    return run
