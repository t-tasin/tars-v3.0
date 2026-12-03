"""Fixtures for the notifier tests: its own database role, a local SMTP server and doubles.

No test reaches a real mail server: the SMTP server here listens on the loopback address
only, in this process, and the owner address and credentials are obviously fake."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import ssl
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Any
from uuid import UUID, uuid4

import pytest
from aiosmtpd.controller import Controller
from aiosmtpd.smtp import SMTP, AuthResult, LoginPassword
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from pydantic import SecretStr

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.notifier.smtp import SmtpSender
from tests.db.helpers import execute

OWNER = "owner@example.invalid"
FROM = "tars@example.invalid"
USERNAME = "fake-user"
PASSWORD = "fake-password-NOT-REAL-7731"


@dataclass
class Received:
    envelope_from: str
    recipients: list[str]
    message: EmailMessage


@dataclass
class FakeSmtpServer:
    host: str
    port: int
    kind: str = "plain"  # plain, starttls or implicit
    client_context: ssl.SSLContext | None = None  # trusts this server's certificate
    accept_login: bool = True
    refuse_data: bool = False
    refuse_marker: str | None = None  # refuse (5xx) a message whose text contains this
    quit_reply: str | None = None  # answer QUIT with this instead of 221
    stall: str | None = None  # "ehlo", "auth", "data_command" or "data": stop answering there
    stall_ehlo_index: int = 1  # which EHLO of a connection the "ehlo" stall applies to
    gate: asyncio.Event = field(default_factory=asyncio.Event)
    stalled: threading.Event = field(default_factory=threading.Event)
    connection_lost: threading.Event = field(default_factory=threading.Event)
    release: Callable[[], None] = lambda: None  # lets a stalled server go on
    received: list[Received] = field(default_factory=list)
    logins: list[tuple[str, str]] = field(default_factory=list)

    def sender(self, **changes: Any) -> SmtpSender:
        if self.kind == "plain":
            args: dict[str, Any] = {"username": "", "password": SecretStr(""), "starttls": False}
        else:
            args = {
                "username": USERNAME,
                "password": SecretStr(PASSWORD),
                "starttls": self.kind == "starttls",
                "implicit_tls": self.kind == "implicit",
                "ssl_context": self.client_context,
            }
        args |= {"host": self.host, "port": self.port, "from_addr": FROM}
        return SmtpSender(**{**args, **changes})


class _Handler:
    def __init__(self, server: FakeSmtpServer) -> None:
        self._server = server

    async def handle_DATA(self, server, session, envelope):  # noqa: N802 (aiosmtpd hook name)
        parsed = BytesParser(policy=policy.default).parsebytes(envelope.original_content)
        marker = self._server.refuse_marker
        if self._server.stall == "data":
            await _stall(self._server)
        if self._server.refuse_data or (marker and marker in parsed.get_content()):
            return "554 Transaction failed"
        self._server.received.append(Received(envelope.mail_from, list(envelope.rcpt_tos), parsed))
        return "250 OK"


async def _stall(state: FakeSmtpServer) -> None:
    """Stop answering until released. The loss signal restarts here, so an upgrade of the
    connection to TLS before this point does not count as the client hanging up."""
    state.connection_lost.clear()
    state.stalled.set()
    await state.gate.wait()


@dataclass(frozen=True)
class Cert:
    certfile: str
    keyfile: str
    pem: str


@pytest.fixture(scope="session")
def throwaway_cert(tmp_path_factory) -> Cert:
    """A self-signed certificate for 127.0.0.1 and localhost, made for this test run."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    directory = tmp_path_factory.mktemp("cert")
    certfile, keyfile = directory / "cert.pem", directory / "key.pem"
    pem = cert.public_bytes(serialization.Encoding.PEM)
    certfile.write_bytes(pem)
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return Cert(str(certfile), str(keyfile), pem.decode())


def _free_port() -> int:
    with socket.socket() as probe:  # the controller's readiness check needs a real port
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _start(kind: str, cert: Cert | None) -> Iterator[FakeSmtpServer]:
    port = _free_port()
    state = FakeSmtpServer(host="127.0.0.1", port=port, kind=kind)

    def authenticate(_server, _session, _envelope, mechanism, auth_data) -> AuthResult:
        login = (
            (auth_data.login.decode(), auth_data.password.decode())
            if isinstance(auth_data, LoginPassword)
            else ("?", "?")
        )
        state.logins.append(login)
        return AuthResult(
            success=state.accept_login and login == (USERNAME, PASSWORD), handled=False
        )

    class _Smtp(SMTP):
        async def smtp_EHLO(self, hostname):  # noqa: N802 (aiosmtpd hook name)
            self._ehlos = getattr(self, "_ehlos", 0) + 1
            if state.stall == "ehlo" and self._ehlos == state.stall_ehlo_index:
                await _stall(state)
            return await super().smtp_EHLO(hostname)

        async def smtp_AUTH(self, arg):  # noqa: N802 (aiosmtpd hook name)
            if state.stall == "auth":
                await _stall(state)
            return await super().smtp_AUTH(arg)

        async def smtp_DATA(self, arg):  # noqa: N802 (aiosmtpd hook name)
            if state.stall == "data_command":  # before the 354 that invites the message
                await _stall(state)
            return await super().smtp_DATA(arg)

        def connection_lost(self, exc):
            state.connection_lost.set()
            super().connection_lost(exc)

        async def smtp_QUIT(self, arg):  # noqa: N802 (aiosmtpd hook name)
            if state.quit_reply is None:
                return await super().smtp_QUIT(arg)
            await self.push(state.quit_reply)
            self.transport.close()

    class _Controller(Controller):
        def factory(self):
            return _Smtp(self.handler, **self.SMTP_kwargs)

    options: dict[str, Any] = {"authenticator": authenticate}
    if kind != "plain":
        assert cert is not None
        server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_context.load_cert_chain(cert.certfile, cert.keyfile)
        state.client_context = ssl.create_default_context(cadata=cert.pem)
        options["ssl_context" if kind == "implicit" else "tls_context"] = server_context
        options["auth_required"] = True
        # The connection is TLS from the first byte; aiosmtpd does not count that as TLS for AUTH.
        options["auth_require_tls"] = kind != "implicit"
    else:
        options["auth_require_tls"] = False
    controller = _Controller(_Handler(state), hostname="127.0.0.1", port=port, **options)
    controller.start()
    state.release = lambda: controller.loop.call_soon_threadsafe(state.gate.set)
    try:
        yield state
    finally:
        controller.stop()


@pytest.fixture
def smtp_server() -> Iterator[FakeSmtpServer]:
    """A plain SMTP server on 127.0.0.1 in this process; no credentials are sent to it."""
    yield from _start("plain", None)


@pytest.fixture
def starttls_server(throwaway_cert) -> Iterator[FakeSmtpServer]:
    """Offers STARTTLS with a throwaway certificate and requires login after it."""
    yield from _start("starttls", throwaway_cert)


@pytest.fixture
def implicit_tls_server(throwaway_cert) -> Iterator[FakeSmtpServer]:
    """TLS from the first byte (port 465 style), throwaway certificate, login required."""
    yield from _start("implicit", throwaway_cert)


@pytest.fixture
def closed_port() -> int:
    """A loopback port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def bus(redis, notifier_db: Database) -> EventBus:
    """The event bus as the notifier itself uses it: through the notifier's own role."""
    return EventBus(redis, notifier_db)


@pytest.fixture
def notifier_db(db_as: Callable[[str], Database]) -> Database:
    """The notifier's own database role: only what it may do in production."""
    return db_as("tars_notifier")


class RecordingSender:
    """A sender double: records messages, and fails on demand with the error it is given."""

    def __init__(self) -> None:
        self.sent: list[tuple[EmailMessage, str]] = []
        self.fail_with: BaseException | None = None

    async def send(self, msg: EmailMessage, to_addr: str) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.sent.append((msg, to_addr))


@pytest.fixture
def recording_sender() -> RecordingSender:
    return RecordingSender()


async def insert_notification(
    migrator: Database,
    *,
    kind: str = "alert:something_new",
    payload: str = '{"kind": "something_new", "detail": "x"}',
    status: str = "pending",
    attempts: int = 0,
    seq: int | None = None,
    threshold: str | None = None,
) -> UUID:
    """A notification row written as the migrator, which owns the table."""
    new_id = uuid4()
    await execute(
        migrator,
        "INSERT INTO notifications(id, kind, payload, delivery_status, attempts,"
        " source_event_seq, threshold) VALUES (:i, :k, CAST(:p AS jsonb), :s, :a, :q, :t)",
        i=new_id,
        k=kind,
        p=payload,
        s=status,
        a=attempts,
        q=seq,
        t=threshold,
    )
    return new_id


async def notification_rows(db: Database) -> list[dict[str, Any]]:
    rows = await execute(
        db,
        "SELECT id, kind, delivery_status, sent_at, attempts, last_error, source_event_seq,"
        " payload FROM notifications ORDER BY source_event_seq NULLS FIRST, kind",
    )
    names = [
        "id",
        "kind",
        "delivery_status",
        "sent_at",
        "attempts",
        "last_error",
        "source_event_seq",
        "payload",
    ]
    return [dict(zip(names, r, strict=True)) for r in rows]


async def event_types(db: Database, type_: str | None = None) -> list[tuple[str, dict]]:
    sql = "SELECT type, payload FROM events"
    rows = await execute(
        db,
        sql + (" WHERE type = :t" if type_ else "") + " ORDER BY seq",
        **({"t": type_} if type_ else {}),
    )
    return [(r[0], r[1]) for r in rows]


NOW = datetime(2031, 3, 10, 12, tzinfo=UTC)
