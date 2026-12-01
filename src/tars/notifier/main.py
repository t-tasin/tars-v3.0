"""The notifier process (`tars-notifier`).

Every 30 seconds: turn new `alert.raised` events into notification rows, then send what is
pending. `tars-notifier send-test` sends one test message and exits 0 only when the mail
server accepted it; it is the deploy check for the mail settings.
"""

from __future__ import annotations

import argparse
import asyncio
import ssl
import sys
from collections.abc import Sequence
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from redis.asyncio import Redis

from tars.core.bus import EventBus
from tars.core.db import Database
from tars.core.errors import describe_error
from tars.core.logging import configure_logging, get_logger
from tars.core.settings import ServiceSettings
from tars.ledger.budget import load_budget_config
from tars.notifier.delivery import Sender, deliver_pending, relay_alerts
from tars.notifier.smtp import SmtpDeliveryError, SmtpSender, check_address, check_transport

log = get_logger(__name__)

INTERVAL_SECONDS = 30


class NotifierSettings(ServiceSettings):
    smtp_host: str = Field(repr=False)
    smtp_port: int = 587
    smtp_username: str = Field(repr=False)
    smtp_password: SecretStr
    smtp_starttls: bool = True
    smtp_implicit_tls: bool = False
    mail_from: str = Field(repr=False)
    owner_email: str = Field(repr=False)
    redis_url: SecretStr
    # Read only for the order of the budget lines in a warning; a missing file is not fatal.
    budget_path: Path = Path("config/budget.yaml")

    @field_validator("mail_from", "owner_email")
    @classmethod
    def _one_plain_address(cls, value: str) -> str:
        try:
            return check_address(value)
        except ValueError:
            raise ValueError("must be one plain mail address") from None

    @model_validator(mode="after")
    def _no_login_without_encryption(self) -> NotifierSettings:
        check_transport(
            self.smtp_host,
            self.smtp_username,
            self.smtp_password.get_secret_value(),
            starttls=self.smtp_starttls,
            implicit_tls=self.smtp_implicit_tls,
        )
        return self


class SettingsError(Exception):
    """Settings that cannot be loaded. Names the variables only, never their values."""


def load_settings(**overrides: Any) -> NotifierSettings:
    """Settings from the environment. pydantic's own error text repeats the values it was
    given, passwords included, so it is replaced by a list of variable names."""
    try:
        return NotifierSettings(**overrides)
    except ValidationError as exc:
        names = {"TARS_" + str(e["loc"][0]).upper() for e in exc.errors() if e["loc"]}
        if any(not e["loc"] for e in exc.errors()):  # the combination of settings is refused
            names |= {
                "TARS_SMTP_HOST",
                "TARS_SMTP_USERNAME",
                "TARS_SMTP_PASSWORD",
                "TARS_SMTP_STARTTLS",
                "TARS_SMTP_IMPLICIT_TLS",
            }
        names = sorted(names)
        raise SettingsError("missing or invalid settings: " + ", ".join(names)) from None


def build_sender(
    settings: NotifierSettings, *, ssl_context: ssl.SSLContext | None = None
) -> SmtpSender:
    return SmtpSender(
        settings.smtp_host,
        settings.smtp_port,
        settings.smtp_username,
        settings.smtp_password,
        settings.mail_from,
        settings.smtp_starttls,
        implicit_tls=settings.smtp_implicit_tls,
        ssl_context=ssl_context,
    )


async def tick(
    db: Database,
    sender: Sender,
    to_addr: str,
    bus: EventBus,
    *,
    line_order: Sequence[str] = (),
) -> tuple[int, int]:
    """One round: relay alerts, then deliver. A failing step is logged and does not stop the
    other. Returns (rows relayed, messages sent)."""
    relayed = sent = 0
    try:
        relayed = await relay_alerts(db, bus)
    except Exception as exc:
        log.error("notifier.tick_failed", step="relay_alerts", error=describe_error(exc))
    try:
        sent = await deliver_pending(db, sender, to_addr, bus, line_order=line_order)
    except Exception as exc:
        log.error("notifier.tick_failed", step="deliver_pending", error=describe_error(exc))
    return relayed, sent


async def send_test(
    settings: NotifierSettings, *, ssl_context: ssl.SSLContext | None = None
) -> int:
    """Send one test message. 0 when the mail server accepted it, 1 otherwise."""
    message = EmailMessage()
    message["Subject"] = "TARS notifier test message"
    message.set_content("This is a test message from the TARS notifier. No action is needed.\n")
    try:
        await build_sender(settings, ssl_context=ssl_context).send(message, settings.owner_email)
    except Exception as exc:
        detail = str(exc) if isinstance(exc, SmtpDeliveryError) else describe_error(exc)
        print(f"send-test failed: {detail}", file=sys.stderr)
        return 1
    print("send-test: accepted by the mail server")
    return 0


async def run() -> None:
    configure_logging(json=True)
    settings = load_settings()
    db = Database(settings.database_dsn.get_secret_value())
    redis = Redis.from_url(settings.redis_url.get_secret_value())
    bus = EventBus(redis, db)
    sender = build_sender(settings)
    try:
        line_order = list(load_budget_config(settings.budget_path).lines)
    except Exception as exc:  # only the order of lines in a warning depends on it
        log.warning("notifier.budget_not_loaded", error=describe_error(exc))
        line_order = []
    try:
        while True:
            await tick(db, sender, settings.owner_email, bus, line_order=line_order)
            await asyncio.sleep(INTERVAL_SECONDS)
    finally:
        await redis.aclose()
        await db.dispose()


def cli(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tars-notifier")
    parser.add_argument("command", nargs="?", choices=["send-test"])
    args = parser.parse_args(argv)
    try:
        if args.command == "send-test":
            sys.exit(asyncio.run(send_test(load_settings())))
        asyncio.run(run())
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
