"""Sending one message through the owner's mail server.

Errors raised here describe the failure by class and SMTP reply code only. The server's reply
text and the library's message are dropped, and the original exception is not chained, so
neither the password nor anything the server said can reach a log, an event or a stored row.
"""

from __future__ import annotations

import asyncio
import copy
import re
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from pydantic import SecretStr

TIMEOUT_SECONDS = 30
_ADDRESS = re.compile(r"[^\s<>,;\"'\\\x00-\x1f\x7f]+@[^\s<>,;\"'\\\x00-\x1f\x7f]+")


class SmtpDeliveryError(Exception):
    """A send that did not complete. The message is safe to store and to log."""


def check_address(address: str) -> str:
    """The address, or ValueError when it could carry a line break or a second recipient."""
    if not _ADDRESS.fullmatch(address):
        raise ValueError("not a single plain mail address")
    return address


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
    ) -> None:
        self._host = host
        self._port = port
        self._username = username
        self._password = password
        self._from = check_address(from_addr)
        self._starttls = starttls

    def __repr__(self) -> str:
        return f"SmtpSender(host={self._host!r}, port={self._port!r})"

    async def send(self, msg: EmailMessage, to_addr: str) -> None:
        try:
            check_address(to_addr)
        except ValueError:
            raise SmtpDeliveryError("invalid recipient address") from None
        try:
            await asyncio.to_thread(self._send_blocking, msg, to_addr)
        except (smtplib.SMTPException, OSError, ssl.SSLError, EOFError) as exc:
            raise SmtpDeliveryError(_describe(exc)) from None

    def _send_blocking(self, msg: EmailMessage, to_addr: str) -> None:
        outgoing = copy.deepcopy(msg)
        for name in ("From", "To", "Date", "Message-ID"):
            del outgoing[name]
        outgoing["From"] = self._from
        outgoing["To"] = to_addr
        outgoing["Date"] = formatdate(localtime=False)
        outgoing["Message-ID"] = make_msgid(domain=self._from.rsplit("@", 1)[1])
        with smtplib.SMTP(self._host, self._port, timeout=TIMEOUT_SECONDS) as client:
            client.ehlo()
            if self._starttls:
                client.starttls(context=ssl.create_default_context())
                client.ehlo()
            if self._username:
                client.login(self._username, self._password.get_secret_value())
            client.send_message(outgoing, from_addr=self._from, to_addrs=[to_addr])
