import ipaddress
import socket
from collections.abc import Callable, Iterator
from typing import Any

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
from tests.ledger.conftest import budget, ledger, ledger_factory, seeded  # noqa: F401


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any test that resolves a name or connects anywhere but the test containers.

    Names are never looked up (an IP literal needs no lookup) and the only ports that may be
    connected to are those of the database and cache containers the test itself uses. A
    violation is recorded as well as raised, so code that swallows the error still fails the
    test.
    """
    allowed_ports: set[int] = set()
    if "migrated_db" in request.fixturenames:
        allowed_ports.add(request.getfixturevalue("migrated_db").port)
    if "redis_url" in request.fixturenames:
        allowed_ports.add(int(request.getfixturevalue("redis_url").rsplit(":", 1)[1].split("/")[0]))
    allowed_hosts = {"localhost", "127.0.0.1", "::1"}
    violations: list[str] = []
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        try:
            ipaddress.ip_address(name)
        except (ValueError, TypeError):
            if name not in allowed_hosts and not (
                isinstance(name, str) and name.endswith(".local")
            ):
                violations.append(f"lookup of {name!r}")
                raise OSError("name lookups are not allowed in gateway tests") from None
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(self, address):
        port = address[1] if isinstance(address, tuple) and len(address) > 1 else None
        if port not in allowed_ports:
            violations.append(f"connection to {address!r}")
            raise OSError("network connections are not allowed in gateway tests")
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    yield
    assert violations == []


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
