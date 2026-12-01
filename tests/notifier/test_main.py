"""The notifier process: settings, the tick, the deploy check and the credit-monitor handoff."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tars.core.events import Event
from tars.creditmon.thresholds import check_thresholds
from tars.notifier.main import NotifierSettings, SettingsError, load_settings, send_test, tick
from tars.ops.admin import apply_budget_config
from tests.db.helpers import execute
from tests.ledger.helpers import FIRST, set_effective_spend
from tests.notifier.conftest import (
    OWNER,
    PASSWORD,
    FakeSmtpServer,
    event_types,
    notification_rows,
)

DSN = "postgresql://tars_notifier:x@127.0.0.1:1/tars"
ENV = {
    "database_dsn": DSN,
    "redis_url": "redis://127.0.0.1:1/0",
    "smtp_host": "127.0.0.1",
    "smtp_port": 2525,
    "smtp_username": "fake-user",
    "smtp_password": PASSWORD,
    "mail_from": "tars@example.invalid",
    "owner_email": OWNER,
}


def settings(**changes) -> NotifierSettings:
    return NotifierSettings(_env_file=None, **{**ENV, **changes})


def test_settings_hold_the_password_as_a_secret():
    cfg = settings()
    assert PASSWORD not in repr(cfg) and PASSWORD not in str(cfg)
    assert cfg.smtp_password.get_secret_value() == PASSWORD
    assert cfg.smtp_starttls is True


@pytest.mark.parametrize("missing", ["smtp_host", "smtp_password", "mail_from", "owner_email"])
def test_settings_need_every_mail_value_and_the_error_shows_no_values(missing):
    values = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(SettingsError) as caught:
        load_settings(_env_file=None, **values)
    assert "TARS_" + missing.upper() in str(caught.value)
    assert PASSWORD not in str(caught.value) and DSN not in str(caught.value)
    assert caught.value.__cause__ is None


def test_settings_reject_an_address_with_a_line_break():
    with pytest.raises(ValidationError):
        settings(owner_email="a@example.invalid\r\nBcc: b@example.invalid")


def test_settings_read_the_environment_names(monkeypatch):
    for key, value in ENV.items():
        monkeypatch.setenv("TARS_" + key.upper(), str(value))
    cfg = NotifierSettings(_env_file=None)
    assert cfg.smtp_port == 2525 and cfg.owner_email == OWNER


async def test_send_test_exits_zero_on_acceptance(smtp_server, capsys):
    cfg = settings(smtp_port=smtp_server.port)
    assert await send_test(cfg, starttls=False) == 0
    (got,) = smtp_server.received
    assert got.recipients == [OWNER]
    assert "test" in got.message["Subject"].lower()
    out = capsys.readouterr()
    assert PASSWORD not in out.out + out.err


async def test_send_test_exits_nonzero_when_the_server_refuses(smtp_server, capsys):
    smtp_server.refuse_data = True
    assert await send_test(settings(smtp_port=smtp_server.port), starttls=False) != 0
    out = capsys.readouterr()
    assert PASSWORD not in out.out + out.err


async def test_send_test_exits_nonzero_on_bad_login(smtp_server, capsys):
    smtp_server.accept_login = False
    assert await send_test(settings(smtp_port=smtp_server.port), starttls=False) != 0
    out = capsys.readouterr()
    assert PASSWORD not in out.out + out.err and "535" in out.err


async def test_send_test_exits_nonzero_when_nothing_listens(closed_port):
    assert await send_test(settings(smtp_port=closed_port), starttls=False) != 0


async def test_tick_relays_then_delivers(notifier_db, bus, smtp_server):
    await bus.publish(
        Event(type="alert.raised", source="t", payload={"kind": "backup_copy_failed"})
    )
    relayed, sent = await tick(notifier_db, smtp_server.sender(), OWNER, bus)
    assert (relayed, sent) == (1, 1)
    assert await tick(notifier_db, smtp_server.sender(), OWNER, bus) == (0, 0)
    assert len(smtp_server.received) == 1


async def test_a_failing_step_is_logged_and_does_not_stop_the_tick(
    notifier_db, bus, smtp_server, monkeypatch, log_entries
):
    from tars.notifier import main

    async def broken(*_a, **_k):
        raise RuntimeError(f"db down {PASSWORD}")

    monkeypatch.setattr(main, "relay_alerts", broken)
    await bus.publish(
        Event(type="alert.raised", source="t", payload={"kind": "backup_copy_failed"})
    )
    assert await tick(notifier_db, smtp_server.sender(), OWNER, bus) == (0, 0)
    failed = [e for e in log_entries if e["event"] == "notifier.tick_failed"]
    assert failed and PASSWORD not in json.dumps(log_entries, default=str)


async def test_a_warning_from_the_credit_monitor_is_emailed(
    db_as, migrator, bus, smtp_server, tmp_path
):
    """The row and payload the credit monitor writes are what the notifier can render."""
    from tars.ledger.budget import load_budget_config
    from tests.creditmon.conftest import BUDGET_YAML, add_spend  # noqa: F401

    path = tmp_path / "budget.yaml"
    path.write_text(BUDGET_YAML.replace("thresholds: [0.5, 0.8]", "thresholds: [0.5, 0.75, 0.9]"))
    budget = load_budget_config(path)
    await apply_budget_config(migrator, budget, FIRST)
    await set_effective_spend(migrator, Decimal("76"), datetime(2031, 3, 10, tzinfo=UTC))
    creditmon = db_as("tars_creditmon")
    from tars.core.bus import EventBus

    await check_thresholds(
        creditmon, budget, datetime(2031, 3, 12, 12, tzinfo=UTC), EventBus(bus._redis, creditmon)
    )
    notifier = db_as("tars_notifier")
    assert await tick(notifier, smtp_server.sender(), OWNER, bus) == (0, 2)
    subjects = sorted(g.message["Subject"] for g in smtp_server.received)
    assert subjects == [
        "TARS credit at 50% for cycle starting 2031-03-02",
        "TARS credit at 75% for cycle starting 2031-03-02",
    ]
    body = smtp_server.received[0].message.get_content()
    assert "Spend to date: $76.00" in body and "agents: $76.00" in body
    assert all(r["delivery_status"] == "sent" for r in await notification_rows(notifier))
    assert await event_types(migrator, "notification.failed") == []
    assert await execute(migrator, "SELECT count(*) FROM notifications") == [(2,)]


def test_the_test_server_is_loopback_only(smtp_server: FakeSmtpServer):
    assert smtp_server.host == "127.0.0.1"
