"""Sending pending notifications: once each, bounded retries, nothing secret in what is stored,
and an unavailable mail server shows up in the log and as an event."""

from __future__ import annotations

import contextlib
import json

import pytest

from tars.core.db import Database
from tars.notifier import delivery
from tars.notifier.delivery import MAX_ATTEMPTS, deliver_pending
from tars.notifier.smtp import SmtpDeliveryError
from tests.notifier.conftest import (
    FROM,
    OWNER,
    PASSWORD,
    FakeSmtpServer,
    RecordingSender,
    event_types,
    insert_notification,
    notification_rows,
)


async def test_pending_notification_delivered_once(notifier_db, migrator, bus, smtp_server):
    await insert_notification(migrator, payload='{"kind": "something_new", "detail": "hello"}')
    sender = smtp_server.sender()
    assert await deliver_pending(notifier_db, sender, OWNER, bus) == 1
    assert await deliver_pending(notifier_db, sender, OWNER, bus) == 0

    (got,) = smtp_server.received
    assert got.recipients == [OWNER] and got.envelope_from == FROM
    assert got.message["To"] == OWNER and got.message["From"] == FROM
    assert "something_new" in got.message["Subject"]
    assert "detail: hello" in got.message.get_content()

    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "sent" and row["attempts"] == 1
    assert row["sent_at"] is not None and row["sent_at"].utcoffset().total_seconds() == 0
    assert row["last_error"] is None


async def test_failed_send_leaves_log_and_event(  # COST-13
    notifier_db, migrator, bus, closed_port, log_entries
):
    await insert_notification(migrator)
    broken = FakeSmtpServer("127.0.0.1", closed_port).sender()
    assert await deliver_pending(notifier_db, broken, OWNER, bus) == 0

    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "pending" and row["attempts"] == 1
    assert row["last_error"]
    types = await event_types(migrator, "notification.failed")
    assert len(types) == 1
    payload = types[0][1]
    assert payload["notification_id"] == str(row["id"]) and payload["attempts"] == 1
    assert payload["final"] is False
    assert any(e["event"] == "notifier.send_failed" for e in log_entries)


async def test_failure_then_retry_delivers(notifier_db, migrator, bus, smtp_server):
    await insert_notification(migrator)
    smtp_server.refuse_data = True
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 0
    smtp_server.refuse_data = False
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 1
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "sent" and row["attempts"] == 2
    assert len(smtp_server.received) == 1


async def test_attempts_are_bounded_then_the_row_is_failed(
    notifier_db, migrator, bus, recording_sender: RecordingSender
):
    await insert_notification(migrator)
    recording_sender.fail_with = SmtpDeliveryError("SMTPServerDisconnected")
    for _ in range(MAX_ATTEMPTS + 3):
        await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    (row,) = await notification_rows(notifier_db)
    assert MAX_ATTEMPTS == 5
    assert row["delivery_status"] == "failed" and row["attempts"] == 5
    finals = [p["final"] for _, p in await event_types(migrator, "notification.failed")]
    assert finals == [False] * 4 + [True]
    # A failed row is never tried again.
    recording_sender.fail_with = None
    assert await deliver_pending(notifier_db, recording_sender, OWNER, bus) == 0
    assert recording_sender.sent == []


async def test_a_dead_mail_server_costs_one_attempt_per_run_not_one_per_row(
    notifier_db, migrator, bus, recording_sender: RecordingSender
):
    for seq in (1, 2, 3):
        await insert_notification(migrator, seq=seq)
    recording_sender.fail_with = SmtpDeliveryError("SMTPServerDisconnected")
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    assert [r["attempts"] for r in await notification_rows(notifier_db)] == [1, 0, 0]


@pytest.mark.parametrize("accept_login", [False, True])
async def test_password_never_in_last_error(  # COST-13
    notifier_db, migrator, bus, starttls_server, log_entries, accept_login
):
    await insert_notification(migrator)
    starttls_server.accept_login = accept_login
    starttls_server.refuse_data = accept_login  # refused at DATA, or refused at login
    await deliver_pending(notifier_db, starttls_server.sender(), OWNER, bus)
    stored = json.dumps(await notification_rows(notifier_db), default=str)
    events = json.dumps(await event_types(migrator), default=str)
    logs = json.dumps(log_entries, default=str)
    for where in (stored, events, logs):
        assert PASSWORD not in where
    (row,) = await notification_rows(notifier_db)
    assert row["last_error"]  # something useful is stored


async def test_password_in_a_foreign_exception_message_is_not_stored(
    notifier_db, migrator, bus, recording_sender, log_entries
):
    await insert_notification(migrator)
    recording_sender.fail_with = RuntimeError(f"AUTH failed for {PASSWORD}")
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    (row,) = await notification_rows(notifier_db)
    assert PASSWORD not in row["last_error"] and "RuntimeError" in row["last_error"]
    assert PASSWORD not in json.dumps(await event_types(migrator), default=str)
    assert PASSWORD not in json.dumps(log_entries, default=str)


async def test_the_sender_error_does_not_carry_the_password(starttls_server):
    starttls_server.accept_login = False
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["Subject"] = "t"
    msg.set_content("t")
    with pytest.raises(SmtpDeliveryError) as caught:
        await starttls_server.sender().send(msg, OWNER)
    assert PASSWORD not in str(caught.value) and PASSWORD not in repr(caught.value)
    assert "535" in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


async def test_crash_after_sending_before_marking_sent_resends_and_then_settles(
    notifier_db, migrator, bus, smtp_server, monkeypatch
):
    """The one window where a message can go out twice: the mail is accepted, then the
    process dies before the row says so. The attempt was counted before sending, so the
    repeat is bounded, and the next run marks the row sent."""
    await insert_notification(migrator)
    real_mark = delivery._mark_sent

    async def crash(*_args, **_kwargs):
        raise RuntimeError("process died")

    monkeypatch.setattr(delivery, "_mark_sent", crash)
    with pytest.raises(RuntimeError):
        await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus)
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "pending" and row["attempts"] == 1
    assert len(smtp_server.received) == 1

    monkeypatch.setattr(delivery, "_mark_sent", real_mark)
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 1
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "sent" and row["attempts"] == 2
    assert len(smtp_server.received) == 2
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 0


async def test_a_crash_loop_after_sending_is_bounded(
    notifier_db, migrator, bus, recording_sender, monkeypatch
):
    await insert_notification(migrator)

    async def crash(*_args, **_kwargs):
        raise RuntimeError("process died")

    monkeypatch.setattr(delivery, "_mark_sent", crash)
    for _ in range(MAX_ATTEMPTS + 2):
        with contextlib.suppress(RuntimeError):
            await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    assert len(recording_sender.sent) == MAX_ATTEMPTS
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "failed" and row["last_error"]


async def test_a_row_that_cannot_be_rendered_fails_alone(
    notifier_db, migrator, bus, recording_sender
):
    await insert_notification(migrator, kind="credit_threshold", payload="{}")  # no facts
    await insert_notification(migrator, seq=1)
    assert await deliver_pending(notifier_db, recording_sender, OWNER, bus) == 1
    rows = {r["kind"]: r for r in await notification_rows(notifier_db)}
    assert rows["credit_threshold"]["attempts"] == 1
    assert rows["credit_threshold"]["last_error"] == "KeyError"
    assert rows["alert:something_new"]["delivery_status"] == "sent"


async def test_event_text_cannot_add_mail_headers_on_the_wire(
    notifier_db, migrator, bus, smtp_server
):
    from tars.core.events import Event
    from tars.notifier.delivery import relay_alerts

    evil = "gap\r\nBcc: attacker@example.invalid\r\n\r\nInjected body"
    await bus.publish(
        Event(
            type="alert.raised",
            source="test",
            payload={"kind": evil, "detail": "x\r\nBcc: attacker@example.invalid"},
        )
    )
    assert await relay_alerts(notifier_db, bus) == 1
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 1
    (got,) = smtp_server.received
    assert got.recipients == [OWNER]
    assert got.message["Bcc"] is None
    assert [n for n in got.message if n.lower() == "bcc"] == []
    assert "Injected body" not in got.message.get_content().split("\n\n")[0]


async def test_a_bad_recipient_is_refused_before_connecting(closed_port):
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["Subject"] = "t"
    msg.set_content("t")
    sender = FakeSmtpServer("127.0.0.1", closed_port).sender()
    for bad in ("a@example.invalid\r\nRCPT TO:<b@example.invalid>", "a@example.invalid\n", ""):
        with pytest.raises(SmtpDeliveryError, match="address"):
            await sender.send(msg, bad)


async def test_a_failure_to_publish_the_event_loses_neither_row_nor_log(
    notifier_db: Database, migrator, bus, recording_sender, log_entries, monkeypatch
):
    await insert_notification(migrator)
    recording_sender.fail_with = SmtpDeliveryError("SMTPServerDisconnected")

    async def refuse(_event):
        raise ConnectionError("events unavailable")

    monkeypatch.setattr(bus, "publish", refuse)
    assert await deliver_pending(notifier_db, recording_sender, OWNER, bus) == 0
    (row,) = await notification_rows(notifier_db)
    assert row["attempts"] == 1 and row["last_error"] == "SmtpDeliveryError: SMTPServerDisconnected"
    assert any(e["event"] == "notifier.event_not_published" for e in log_entries)
    assert any(e["event"] == "notifier.send_failed" for e in log_entries)


async def test_the_notification_failed_event_is_published_as_the_notifier_role(
    notifier_db, migrator, bus, recording_sender
):
    await insert_notification(migrator)
    recording_sender.fail_with = SmtpDeliveryError("SMTPServerDisconnected")
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    ((type_, payload),) = await event_types(notifier_db, "notification.failed")
    assert type_ == "notification.failed" and payload["attempts"] == 1
