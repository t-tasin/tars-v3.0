import asyncio
import secrets
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg
import pytest
import structlog
import structlog.testing
from alembic import command
from alembic.config import Config
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer
from redis.asyncio import Redis
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.redis import RedisContainer

from tars.core.bus import EventBus
from tars.core.db import Database, alembic_config_path
from tars.core.logging import configure_logging
from tests.db.helpers import ALL_ROLES, EXPECTED_TABLES

DB_NAME = "tars"

HOST_MARKERS = ("host", "host_muscle")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-host",
        action="store_true",
        default=False,
        help="run tests that need the real host (marked host or host_muscle)",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "host: needs the real host machine")
    config.addinivalue_line("markers", "host_muscle: needs the host's heavy compute")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-host"):
        return
    skip = pytest.mark.skip(reason="needs --run-host")
    for item in items:
        if any(item.get_closest_marker(m) for m in HOST_MARKERS):
            item.add_marker(skip)


@dataclass(frozen=True)
class PgInstance:
    """A throwaway PostgreSQL server with the migrator role and an empty database."""

    host: str
    port: int
    admin_password: str
    database: str = DB_NAME

    def _dsn(self, user: str, password: str, database: str) -> str:
        return f"postgresql://{user}:{password}@{self.host}:{self.port}/{database}"

    @property
    def admin_dsn(self) -> str:
        """Superuser connection to the application database (test setup and inspection only)."""
        return self._dsn("postgres", self.admin_password, self.database)

    def role_dsn(self, role: str) -> str:
        return self._dsn(role, f"test-{role}", self.database)

    def alembic(self, command_name: str, revision: str) -> None:
        """Run an alembic command as the migrator role (in a thread: env.py starts its own loop)."""
        cfg = Config(str(alembic_config_path()))
        cfg.set_main_option("sqlalchemy.url", self.role_dsn("tars_migrator").replace("%", "%%"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(getattr(command, command_name), cfg, revision).result()


async def _admin(dsn: str, *statements: str) -> None:
    conn = await asyncpg.connect(dsn)
    try:
        for statement in statements:
            await conn.execute(statement)
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def pg_container() -> Iterator[PgInstance]:
    """A postgres:17 container; the migrator owns an empty database named tars."""
    password = secrets.token_hex(8)
    with PostgresContainer(
        "postgres:17", username="postgres", password=password, dbname="postgres", driver=None
    ) as container:
        pg = PgInstance(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            admin_password=password,
        )
        asyncio.run(
            _admin(
                pg._dsn("postgres", password, "postgres"),
                "CREATE ROLE tars_migrator LOGIN CREATEROLE PASSWORD 'test-tars_migrator'",
                f"CREATE DATABASE {DB_NAME} OWNER tars_migrator",
            )
        )
        yield pg


@pytest.fixture(scope="session")
def migrated_db(pg_container: PgInstance) -> PgInstance:
    """The container after `alembic upgrade head`, with every service role able to log in."""
    pg_container.alembic("upgrade", "head")
    logins = [
        f"ALTER ROLE {role} LOGIN PASSWORD 'test-{role}'"
        for role in ALL_ROLES
        if role != "tars_migrator"
    ]
    asyncio.run(_admin(pg_container.admin_dsn, *logins))
    return pg_container


@pytest.fixture
def scratch_db(pg_container: PgInstance) -> Iterator[PgInstance]:
    """A second, empty database owned by the migrator, dropped after the test."""
    name = f"scratch_{secrets.token_hex(4)}"
    maintenance = pg_container._dsn("postgres", pg_container.admin_password, "postgres")
    asyncio.run(_admin(maintenance, f"CREATE DATABASE {name} OWNER tars_migrator"))
    try:
        yield replace(pg_container, database=name)
    finally:
        asyncio.run(_admin(maintenance, f"DROP DATABASE {name} WITH (FORCE)"))


@pytest.fixture
def role_dsn(migrated_db: PgInstance) -> Callable[[str], str]:
    return migrated_db.role_dsn


@pytest.fixture
async def db_as(role_dsn: Callable[[str], str]) -> AsyncIterator[Callable[[str], Database]]:
    """Factory for a Database connected as the named role; disposed at teardown."""
    opened: list[Database] = []

    def factory(role: str) -> Database:
        database = Database(role_dsn(role))
        opened.append(database)
        return database

    yield factory
    for database in opened:
        await database.dispose()


@pytest.fixture(autouse=True)
async def _clean_tables(request: pytest.FixtureRequest) -> AsyncIterator[None]:
    """After each database test, empty every table and restore the seeded control state."""
    yield
    if "migrated_db" not in request.fixturenames and "db_as" not in request.fixturenames:
        return
    pg: PgInstance = request.getfixturevalue("migrated_db")
    tables = ", ".join(sorted(EXPECTED_TABLES))
    await _admin(
        pg.admin_dsn,
        f"TRUNCATE {tables} RESTART IDENTITY CASCADE",
        "INSERT INTO control_state(key, value) VALUES ('kill_switch', '{\"engaged\": false}')",
    )


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    """A redis:7 container, shared by the session; tests get a flushed client from `redis`."""
    with RedisContainer("redis:7") as container:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(6379)}/0"


@pytest.fixture
async def redis(redis_url: str) -> AsyncIterator[Redis]:
    client = Redis.from_url(redis_url)
    await client.flushall()
    yield client
    await client.flushall()
    await client.aclose()


@pytest.fixture
async def dead_redis() -> AsyncIterator[Redis]:
    """A client whose server is not there: every command fails with a connection error."""
    client = Redis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=1)
    yield client
    await client.aclose()


@pytest.fixture
def db(db_as: Callable[[str], Database]) -> Database:
    """Connected as the pipeline role: appends events, records runs, asks for approvals."""
    return db_as("tars_pipeline")


@pytest.fixture
def bus(redis: Redis, db: Database) -> EventBus:
    return EventBus(redis, db)


@pytest.fixture
def bus_with_dead_redis(dead_redis: Redis, db: Database) -> EventBus:
    return EventBus(dead_redis, db)


# Tests capture logs by swapping the processors, which cached loggers would ignore, so the
# test session configures logging uncached. The real configuration keeps caching on.
configure_logging(cache_loggers=False)


@pytest.fixture
def log_entries() -> Iterator[list[dict[str, Any]]]:
    """Every structured log event emitted during the test, as dictionaries."""
    capture = structlog.testing.LogCapture()
    structlog.configure(processors=[capture])
    yield capture.entries
    configure_logging(cache_loggers=False)


@pytest.fixture
def in_memory_exporter() -> InMemorySpanExporter:
    """Where the test's tracer sends finished spans; no collector or server involved."""
    return InMemorySpanExporter()


@pytest.fixture
def tracer(in_memory_exporter: InMemorySpanExporter) -> Iterator[Tracer]:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(in_memory_exporter))
    yield provider.get_tracer("tests")
    provider.shutdown()


class FakeClock:
    """A settable, injectable clock: call it for the current test time (UTC)."""

    def __init__(self, start: str) -> None:
        self._now = datetime.fromisoformat(start)

    def __call__(self) -> datetime:
        return self._now

    def set(self, iso: str) -> None:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        self._now = moment.astimezone(UTC)

    def advance(self, **timedelta_kwargs: float) -> None:
        self._now += timedelta(**timedelta_kwargs)

    def ledger_kwargs(self, migrator: Database) -> dict[str, Any]:
        """Keyword arguments that make a `Ledger` use this clock for its own timestamps and
        for the database's cycle decisions (`tars_ensure_cycle_at`, callable only by the
        migrator role, hence `migrator`). Every other statement runs as the ledger's role."""
        return {"clock": self, "cycle_sql": "test_clock", "cycle_db": migrator}


# Fictitious time inside the first test cycle (2031-03-02 to 2031-04-05).
CLOCK_START = "2031-03-10T12:00:00+00:00"


@pytest.fixture
def clock() -> FakeClock:
    """The test time source passed to ledger objects as `clock=`."""
    return FakeClock(CLOCK_START)


@pytest.fixture
def db_clock(clock: FakeClock) -> FakeClock:
    """The same clock object. Build a ledger with `Ledger(..., **db_clock.ledger_kwargs(m))`
    so the database's cycle decisions use this time too and agree with the code on "now"."""
    return clock


@pytest.fixture
def migrator(db_as: Callable[[str], Database]) -> Database:
    """The migrator role: seeds budget rows and may call `tars_ensure_cycle_at`."""
    return db_as("tars_migrator")
