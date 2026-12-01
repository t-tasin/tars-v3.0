"""Fixtures for the notifier tests: its own database role, a local SMTP server and doubles.

No test reaches a real mail server: the SMTP server here listens on the loopback address
only, in this process, and the owner address and credentials are obviously fake."""

from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Any
from uuid import UUID, uuid4

import pytest
from aiosmtpd.controller import Controller
from aiosmtpd.smtp import AuthResult, LoginPassword
from pydantic import SecretStr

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
    accept_login: bool = True
    refuse_data: bool = False
    received: list[Received] = field(default_factory=list)
    logins: list[tuple[str, str]] = field(default_factory=list)

    def sender(self, **changes: Any) -> SmtpSender:
        args: dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "username": USERNAME,
            "password": SecretStr(PASSWORD),
            "from_addr": FROM,
            "starttls": False,
        }
        return SmtpSender(**{**args, **changes})


class _Handler:
    def __init__(self, server: FakeSmtpServer) -> None:
        self._server = server

    async def handle_DATA(self, server, session, envelope):  # noqa: N802 (aiosmtpd hook name)
        if self._server.refuse_data:
            return "554 Transaction failed"
        parsed = BytesParser(policy=policy.default).parsebytes(envelope.original_content)
        self._server.received.append(Received(envelope.mail_from, list(envelope.rcpt_tos), parsed))
        return "250 OK"


@pytest.fixture
def smtp_server() -> Iterator[FakeSmtpServer]:
    """A real SMTP server on 127.0.0.1 in this process that records what it accepts."""
    with socket.socket() as probe:  # the controller's readiness check needs a real port
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    state = FakeSmtpServer(host="127.0.0.1", port=free_port)

    def authenticate(_server, _session, _envelope, mechanism, auth_data) -> AuthResult:
        if isinstance(auth_data, LoginPassword):
            login = auth_data.login.decode(), auth_data.password.decode()
        else:
            login = ("?", "?")
        state.logins.append(login)
        ok = state.accept_login and login == (USERNAME, PASSWORD)
        return AuthResult(success=ok, handled=False)

    controller = Controller(
        _Handler(state),
        hostname="127.0.0.1",
        port=free_port,
        authenticator=authenticate,
        auth_required=True,
        auth_require_tls=False,
    )
    controller.start()
    try:
        yield state
    finally:
        controller.stop()


@pytest.fixture
def closed_port() -> int:
    """A loopback port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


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
) -> UUID:
    """A notification row written as the migrator, which owns the table."""
    new_id = uuid4()
    await execute(
        migrator,
        "INSERT INTO notifications(id, kind, payload, delivery_status, attempts,"
        " source_event_seq) VALUES (:i, :k, CAST(:p AS jsonb), :s, :a, :q)",
        i=new_id,
        k=kind,
        p=payload,
        s=status,
        a=attempts,
        q=seq,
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
