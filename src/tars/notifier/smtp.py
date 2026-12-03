"""Sending one message through the owner's mail server.

A login is only ever sent over a verified TLS connection: implicit TLS (port 465 style) or
STARTTLS, both with the certificate and host name checked. A plain connection is allowed
only without credentials and only to a loopback host, which is what the tests use.

Errors raised here describe the failure by class and SMTP reply code only. The server's reply
text and the library's message are dropped, and the original exception is not chained, so
neither the password nor anything the server said can reach a log, an event or a stored row.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import ipaddress
import re
import smtplib
import socket
import ssl
import threading
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from typing import Any

from pydantic import SecretStr

# Per network operation, and for the whole send including connecting and logging in.
OPERATION_TIMEOUT_SECONDS = 20
DEADLINE_SECONDS = 60.0
_ADDRESS = re.compile(r"[^\s<>,;\"'\\\x00-\x1f\x7f]+@[^\s<>,;\"'\\\x00-\x1f\x7f]+")


class SmtpDeliveryError(Exception):
    """A send that did not complete. The message is safe to store and to log.

    `row_specific` is true when the server refused this message for its own content (a
    permanent reply at the end of the message); the mail server itself is fine.

    `outcome_unknown` is true when the message data was already on the wire when the send
    ended without the server's answer, so the message may have been delivered."""

    def __init__(
        self, summary: str, *, row_specific: bool = False, outcome_unknown: bool = False
    ) -> None:
        super().__init__(summary)
        self.row_specific = row_specific
        self.outcome_unknown = outcome_unknown


class SmtpConfigError(ValueError):
    """Mail settings that would send a login without encryption."""


def check_address(address: str) -> str:
    """The address, or ValueError when it could carry a line break or a second recipient."""
    if not _ADDRESS.fullmatch(address):
        raise ValueError("not a single plain mail address")
    return address


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_transport(
    host: str, username: str, password: str, *, starttls: bool, implicit_tls: bool
) -> None:
    """Refuse a connection that would send credentials unencrypted, or any unencrypted
    connection to a host that is not this machine."""
    if starttls or implicit_tls:
        return
    if username or password:
        raise SmtpConfigError("credentials need TLS or STARTTLS")
    if not is_loopback(host):
        raise SmtpConfigError("a connection without TLS is allowed only to a loopback host")


def _abort(state: dict[str, Any]) -> None:
    """Close whatever the client holds now and every socket it held before: STARTTLS replaces
    the client's socket, so the first one alone is not enough."""
    client = state.get("client")
    sockets = [*state.get("socks", []), getattr(client, "sock", None)]
    for sock in sockets:
        if sock is None:
            continue
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            sock.close()


def _may_be_delivered(state: dict[str, Any]) -> bool:
    return bool(state.get("data_started")) and not state.get("accepted")


class _Cancelled(OSError):
    """Raised inside the worker once the caller has given up on the send."""


def _describe(exc: BaseException) -> str:
    name = type(exc).__name__
    code = getattr(exc, "smtp_code", None)
    return f"{name} ({code})" if isinstance(code, int) else name


class SmtpSender:
    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        password: SecretStr,
        from_addr: str,
        starttls: bool = True,
        *,
        implicit_tls: bool = False,
        ssl_context: ssl.SSLContext | None = None,
        deadline_seconds: float = DEADLINE_SECONDS,
    ) -> None:
        check_transport(
            host,
            username,
            password.get_secret_value(),
            starttls=starttls,
            implicit_tls=implicit_tls,
        )
        self._host = host
        self._port = port
        self._username = username
        self._password = password
        self._from = check_address(from_addr)
        self._implicit_tls = implicit_tls
        self._starttls = starttls and not implicit_tls
        self._ssl_context = ssl_context
        self._deadline = deadline_seconds

    def __repr__(self) -> str:
        return f"SmtpSender(host={self._host!r}, port={self._port!r})"

    async def send(self, msg: EmailMessage, to_addr: str) -> None:
        try:
            check_address(to_addr)
        except ValueError:
            raise SmtpDeliveryError("invalid recipient address") from None
        state: dict[str, Any] = {"cancelled": threading.Event()}
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._send_blocking, msg, to_addr, state), self._deadline
            )
        except TimeoutError:
            # Stop the worker for good: it must not go on and complete the send after this
            # call has reported a failure.
            state["cancelled"].set()
            _abort(state)
            if state.get("accepted"):  # the server took the message just as time ran out
                return
            raise SmtpDeliveryError(
                "TimeoutError", outcome_unknown=_may_be_delivered(state)
            ) from None
        except smtplib.SMTPResponseException as exc:  # the server answered: the outcome is known
            raise SmtpDeliveryError(
                _describe(exc),
                row_specific=isinstance(exc, smtplib.SMTPDataError) and exc.smtp_code >= 500,
            ) from None
        except (smtplib.SMTPException, OSError, ssl.SSLError, EOFError) as exc:
            raise SmtpDeliveryError(
                _describe(exc), outcome_unknown=_may_be_delivered(state)
            ) from None

    def _send_blocking(self, msg: EmailMessage, to_addr: str, state: dict[str, Any]) -> None:
        outgoing = copy.deepcopy(msg)
        for name in ("From", "To", "Date", "Message-ID"):
            del outgoing[name]
        outgoing["From"] = self._from
        outgoing["To"] = to_addr
        outgoing["Date"] = formatdate(localtime=False)
        outgoing["Message-ID"] = make_msgid(domain=self._from.rsplit("@", 1)[1])
        context = self._ssl_context or ssl.create_default_context()
        client: smtplib.SMTP | None = None
        cancelled: threading.Event = state["cancelled"]

        def checkpoint() -> None:
            if cancelled.is_set():
                raise _Cancelled("send abandoned")

        try:
            client = self._connect(context, state)
            checkpoint()
            client.ehlo()
            if self._starttls:
                checkpoint()
                client.starttls(context=context)
                checkpoint()
                client.ehlo()
            if self._username:
                checkpoint()
                client.login(self._username, self._password.get_secret_value())
            checkpoint()
            client.send_message(outgoing, from_addr=self._from, to_addrs=[to_addr])
            state["accepted"] = True
        finally:
            # The message is the server's once it has accepted it; how the goodbye goes
            # does not change that.
            if client is not None and not cancelled.is_set():
                try:
                    client.quit()
                except (smtplib.SMTPException, OSError):
                    pass
                finally:
                    client.close()
            elif client is not None:
                client.close()

    def _connect(self, context: ssl.SSLContext, state: dict[str, Any]) -> smtplib.SMTP:
        """Connect and read the greeting. The socket is kept in `state` so that a send that
        runs past its deadline can be cut short from outside the thread."""
        base = smtplib.SMTP_SSL if self._implicit_tls else smtplib.SMTP

        class Client(base):  # type: ignore[valid-type, misc]
            def _get_socket(self, host: str, port: int, timeout: float) -> Any:
                sock = super()._get_socket(host, port, timeout)
                state["client"] = self
                state.setdefault("socks", []).append(sock)
                if state["cancelled"].is_set():  # the deadline passed while connecting
                    _abort({"socks": [sock]})
                    raise _Cancelled("send abandoned")
                return sock

            def data(self, msg: Any) -> Any:
                state["awaiting_go_ahead"] = True
                try:
                    return super().data(msg)
                finally:
                    state["awaiting_go_ahead"] = False

            def getreply(self) -> Any:
                reply = super().getreply()
                # The message is sent only after the server answers DATA with 354; from
                # then on it may reach the server, so a failure has an unknown outcome.
                if state.get("awaiting_go_ahead") and reply[0] == 354:
                    state["awaiting_go_ahead"] = False
                    state["data_started"] = True
                return reply

        options: dict[str, Any] = {"timeout": OPERATION_TIMEOUT_SECONDS}
        if self._implicit_tls:
            options["context"] = context
        return Client(self._host, self._port, **options)
