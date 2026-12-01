from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import urlsplit

import pytest
from opentelemetry.trace import Tracer
from redis.asyncio import Redis

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.gateway.config import AliasTable, PriceTable, load_price_table
from tars.gateway.providers.fake import FakeProvider
from tars.gateway.providers.llamacpp import LlamaCppProvider
from tars.gateway.service import Gateway
from tars.ledger.reservations import Ledger
from tests.gateway.helpers import (
    EMBED_URL,
    FIXTURES,
    LOCAL_URL,
    LocalServer,
    target,
)
from tests.gateway.network_guard import NetworkGuard
from tests.ledger.conftest import budget, ledger, ledger_factory, seeded  # noqa: F401


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any test that touches the network (see `NetworkGuard`). The containers' own
    hosts and ports are read from the fixtures the test uses, not matched by pattern."""
    hosts: set[str] = set()
    ports: set[int] = set()
    if "migrated_db" in request.fixturenames:
        pg = request.getfixturevalue("migrated_db")
        hosts.add(pg.host)
        ports.add(pg.port)
    if "redis_url" in request.fixturenames:
        parsed = urlsplit(request.getfixturevalue("redis_url"))
        hosts.add(parsed.hostname or "")
        ports.add(parsed.port or 0)
    guard = NetworkGuard(hosts, ports)
    guard.install(monkeypatch)
    yield
    assert guard.violations == []


@pytest.fixture
def gw_db(db_as: Callable[[str], Database]) -> Database:
    """The gateway role: the one the service runs as."""
    return db_as("tars_gateway")


@pytest.fixture
def gw_bus(redis: Redis, gw_db: Database) -> EventBus:
    return EventBus(redis, gw_db)


@pytest.fixture
def fake() -> FakeProvider:
    """Plays the paid provider: every paid alias below is served by it."""
    return FakeProvider([])


@pytest.fixture
def local_server() -> LocalServer:
    return LocalServer()


@pytest.fixture
def aliases() -> AliasTable:
    targets = [
        target("triage-local", "llamacpp", "local-fast", paid=False, base_url=LOCAL_URL),
        target("embed", "llamacpp", "local-embed", paid=False, base_url=EMBED_URL),
        target("rerank", "llamacpp", "local-rerank", paid=False, base_url=LOCAL_URL, enabled=False),
        target("fix-cheap", "fake", "fake-tiered", paid=True),
        target("fix-strong", "fake", "fake-flat", paid=True),
        target("free-fake", "fake", "fake-flat", paid=False),
        target("null-priced", "fake", "fake-null", paid=True),
    ]
    return AliasTable("test", {t.alias: t for t in targets})


@pytest.fixture
def prices() -> PriceTable:
    table = load_price_table(FIXTURES / "prices_fake.yaml")
    return PriceTable(
        table.version,
        table.source_url,
        table.retrieved_on,
        table.verified_on,
        table.batch_multiplier,
        table.models,
        frozenset({"fake-null"}),
    )


@pytest.fixture
def providers(fake: FakeProvider, local_server: LocalServer) -> dict[str, object]:
    return {
        "fake": fake,
        f"llamacpp@{LOCAL_URL}": LlamaCppProvider(LOCAL_URL, local_server.client()),
        f"llamacpp@{EMBED_URL}": LlamaCppProvider(EMBED_URL, local_server.client()),
    }


@pytest.fixture
def build_gateway(
    aliases: AliasTable,
    prices: PriceTable,
    ledger: Ledger,  # noqa: F811
    gw_db: Database,
    gw_bus: EventBus,
    providers: dict[str, object],
    tracer: Tracer,
) -> Callable[..., Gateway]:
    """A gateway on the real database; any part can be replaced by keyword."""

    def build(**over: Any) -> Gateway:
        parts: dict[str, Any] = {
            "aliases": aliases,
            "prices": prices,
            "ledger": ledger,
            "db": gw_db,
            "bus": gw_bus,
            "providers": providers,
            "tracer": tracer,
        }
        parts.update(over)
        return Gateway(**parts)

    return build


@pytest.fixture
def gw(build_gateway: Callable[..., Gateway]) -> Gateway:
    return build_gateway()
