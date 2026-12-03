"""One run at a time, encrypted logins, a send that is a success once the server has the
message, rows given up on are announced, and the order and fairness of delivery."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from email.message import EmailMessage

import pytest
from pydantic import SecretStr

from tars.core.events import Event
from tars.notifier import delivery
from tars.notifier.delivery import MAX_ATTEMPTS, deliver_pending, relay_alerts
from tars.notifier.smtp import SmtpConfigError, SmtpDeliveryError, SmtpSender
from tests.db.helpers import execute
from tests.notifier.conftest import (
    OWNER,
    PASSWORD,
    USERNAME,
    FakeSmtpServer,
    event_types,
    insert_notification,
    notification_rows,
)


def message() -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = "t"
    msg.set_content("t")
    return msg


# the relay reads alert rows only -----------------------------------------------------


async def test_the_relay_reads_only_alert_rows(notifier_db, bus, monkeypatch):
    fetched: list[int] = []
    real = delivery._alert_events

    async def counting(db, after, limit):
        rows = await real(db, after, limit)
        fetched.append(len(rows))
        return rows

    monkeypatch.setattr(delivery, "_alert_events", counting)
    for _ in range(30):
        await bus.publish(Event(type="run.started", source="t", payload={}))
    await bus.publish(
        Event(type="alert.raised", source="t", payload={"kind": "backup_copy_failed"})
    )
    for _ in range(30):
        await bus.publish(Event(type="run.finished", source="t", payload={}))
    assert await relay_alerts(notifier_db, bus) == 1
    assert sum(fetched) == 1
    fetched.clear()
    assert await relay_alerts(notifier_db, bus) == 0
    assert sum(fetched) == 0


async def test_the_events_table_has_an_index_on_type_and_seq(migrator):
    rows = await execute(migrator, "SELECT indexdef FROM pg_indexes WHERE tablename = 'events'")
    assert any("(type, seq)" in r[0] for r in rows)


# one delivery run at a time ----------------------------------------------------------


class GatedSender:
    """Holds its first send open until told to go on."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.go = asyncio.Event()
        self.sent: list[EmailMessage] = []

    async def send(self, msg: EmailMessage, to_addr: str) -> None:
        self.entered.set()
        await self.go.wait()
        self.sent.append(msg)


async def test_two_instances_send_one_email(db_as, migrator, bus):
    await insert_notification(migrator)
    first, second = db_as("tars_notifier"), db_as("tars_notifier")
    sender = GatedSender()
    running = asyncio.create_task(deliver_pending(first, sender, OWNER, bus))
    await asyncio.wait_for(sender.entered.wait(), 10)
    # The second instance finds a run in progress and does nothing.
    assert await asyncio.wait_for(deliver_pending(second, sender, OWNER, bus), 10) == 0
    sender.go.set()
    assert await asyncio.wait_for(running, 10) == 1
    assert len(sender.sent) == 1
    (row,) = await notification_rows(first)
    assert row["delivery_status"] == "sent" and row["attempts"] == 1


async def test_the_lock_is_released_after_a_run_and_after_a_crash(
    db_as, migrator, bus, recording_sender
):
    await insert_notification(migrator)
    recording_sender.fail_with = RuntimeError("boom")
    other = db_as("tars_notifier")
    await deliver_pending(other, recording_sender, OWNER, bus)  # fails inside the run
    recording_sender.fail_with = None
    assert await deliver_pending(db_as("tars_notifier"), recording_sender, OWNER, bus) == 1


async def test_a_dead_holder_does_not_block_delivery(db_as, migrator, bus, recording_sender):
    """The lock belongs to a database session, so when its connection goes the lock goes."""
    await insert_notification(migrator)
    holder = db_as("tars_notifier")
    async with holder.engine.connect() as conn:
        await conn.exec_driver_sql(f"SELECT pg_advisory_lock({delivery.DELIVERY_LOCK})")
        await conn.invalidate()  # the connection is closed for good, as if the process died
    assert await deliver_pending(db_as("tars_notifier"), recording_sender, OWNER, bus) == 1


# logins only over verified TLS --------------------------------------------------------


def test_plaintext_with_a_password_to_a_remote_host_is_refused_before_connecting(closed_port):
    with pytest.raises(SmtpConfigError):
        SmtpSender(
            "mail.example.invalid",
            closed_port,
            USERNAME,
            SecretStr(PASSWORD),
            "a@example.invalid",
            starttls=False,
        )


def test_plaintext_with_a_password_is_refused_even_on_loopback(closed_port):
    with pytest.raises(SmtpConfigError):
        SmtpSender(
            "127.0.0.1",
            closed_port,
            USERNAME,
            SecretStr(PASSWORD),
            "a@example.invalid",
            starttls=False,
        )


def test_plaintext_without_credentials_to_a_remote_host_is_refused(closed_port):
    with pytest.raises(SmtpConfigError):
        SmtpSender(
            "mail.example.invalid",
            closed_port,
            "",
            SecretStr(""),
            "a@example.invalid",
            starttls=False,
        )


async def test_starttls_not_offered_is_refused_before_login(smtp_server):
    sender = smtp_server.sender(starttls=True, username=USERNAME, password=SecretStr(PASSWORD))
    with pytest.raises(SmtpDeliveryError):
        await sender.send(message(), OWNER)
    assert smtp_server.logins == [] and smtp_server.received == []


async def test_starttls_with_a_trusted_certificate_logs_in_and_sends(starttls_server):
    await starttls_server.sender().send(message(), OWNER)
    assert starttls_server.logins == [(USERNAME, PASSWORD)]
    assert len(starttls_server.received) == 1


async def test_an_untrusted_certificate_is_refused_before_login_starttls(starttls_server):
    with pytest.raises(SmtpDeliveryError) as caught:
        await starttls_server.sender(ssl_context=None).send(message(), OWNER)
    assert "SSLCertVerificationError" in str(caught.value) or "SSL" in str(caught.value)
    assert starttls_server.logins == [] and starttls_server.received == []


async def test_implicit_tls_works_with_an_explicitly_trusted_certificate(implicit_tls_server):
    await implicit_tls_server.sender().send(message(), OWNER)
    assert implicit_tls_server.logins == [(USERNAME, PASSWORD)]
    assert len(implicit_tls_server.received) == 1


async def test_an_untrusted_certificate_is_refused_before_login_implicit(implicit_tls_server):
    with pytest.raises(SmtpDeliveryError):
        await implicit_tls_server.sender(ssl_context=None).send(message(), OWNER)
    assert implicit_tls_server.logins == [] and implicit_tls_server.received == []


async def test_a_send_has_an_overall_deadline():
    async def silent(_reader, writer):
        await asyncio.sleep(30)
        writer.close()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    sender = FakeSmtpServer("127.0.0.1", port).sender(deadline_seconds=0.3)
    try:
        with pytest.raises(SmtpDeliveryError, match="Timeout"):
            await asyncio.wait_for(sender.send(message(), OWNER), 10)
    finally:
        server.close()


# acceptance is success, whatever QUIT says -------------------------------------------


async def test_an_error_on_quit_after_acceptance_is_still_a_success(
    notifier_db, migrator, bus, smtp_server
):
    smtp_server.quit_reply = "500 no thanks"
    await insert_notification(migrator)
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 1
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 0
    assert len(smtp_server.received) == 1
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "sent" and row["attempts"] == 1


# giving up is announced --------------------------------------------------------------


async def test_a_row_closed_for_used_up_attempts_is_logged_and_announced(
    notifier_db, migrator, bus, recording_sender, log_entries
):
    await insert_notification(migrator, attempts=MAX_ATTEMPTS)
    assert await deliver_pending(notifier_db, recording_sender, OWNER, bus) == 0
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "failed"
    ((_, payload),) = await event_types(migrator, "notification.failed")
    assert payload["final"] is True and payload["notification_id"] == str(row["id"])
    assert any(e["event"] == "notifier.send_failed" and e.get("final") is True for e in log_entries)
    assert await event_types(migrator, "notification.failed") == [("notification.failed", payload)]
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)  # not announced twice
    assert len(await event_types(migrator, "notification.failed")) == 1


# fairness and order -------------------------------------------------------------


async def test_a_message_the_server_refuses_for_itself_does_not_hold_up_the_rest(
    notifier_db, migrator, bus, smtp_server
):
    smtp_server.refuse_marker = "REJECTME"
    await insert_notification(
        migrator, seq=1, payload='{"kind": "something_new", "detail": "REJECTME"}'
    )
    await insert_notification(migrator, seq=2)
    assert await deliver_pending(notifier_db, smtp_server.sender(), OWNER, bus) == 1
    rows = await notification_rows(notifier_db)
    assert [(r["delivery_status"], r["attempts"]) for r in rows] == [("pending", 1), ("sent", 1)]


CREDIT = json.dumps(
    {
        "threshold": "0.5",
        "cycle_start": "2031-03-02T00:00:00+00:00",
        "cycle_end": "2031-04-05T00:00:00+00:00",
        "cycle_confirmed": True,
        "spend_usd": "50",
        "credit_usd": "100",
        "daily_burn_usd": "5",
        "projected_exhaustion": None,
        "by_line": {"reserve": "1"},
    }
)


async def test_credit_warnings_go_out_lowest_threshold_first_then_alerts_in_order(
    notifier_db, migrator, bus, recording_sender
):
    for threshold in ("0.9", "0.5", "0.75"):
        payload = json.loads(CREDIT) | {"threshold": threshold}
        await insert_notification(
            migrator, kind="credit_threshold", payload=json.dumps(payload), threshold=threshold
        )
    await insert_notification(migrator, seq=7)
    await insert_notification(migrator, seq=3)
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    subjects = [m["Subject"].split(" for ")[0] for m, _ in recording_sender.sent]
    assert subjects[:3] == ["TARS credit at 50%", "TARS credit at 75%", "TARS credit at 90%"]
    assert len(subjects) == 5


# A send past its deadline is stopped in every mode ---------------------------------------


@pytest.mark.parametrize("stage", ["ehlo", "auth", "data_command", "data"])
@pytest.mark.parametrize("kind", ["starttls", "implicit"])
async def test_the_deadline_stops_a_stalled_send_in_every_mode(kind, stage, request):
    server = request.getfixturevalue(
        "starttls_server" if kind == "starttls" else "implicit_tls_server"
    )
    server.stall = stage
    server.stall_ehlo_index = 2 if kind == "starttls" else 1  # the EHLO after the handshake
    sender = server.sender(deadline_seconds=1.0)
    with pytest.raises(SmtpDeliveryError) as caught:
        await asyncio.wait_for(sender.send(message(), OWNER), 15)
    assert "TimeoutError" in str(caught.value)
    # Only a message whose data was already on the wire may have been delivered: a server
    # that never answered DATA with 354 was never sent the message.
    assert caught.value.outcome_unknown is (stage == "data")
    # The connection in use was closed, so the worker cannot finish the send afterwards.
    assert server.stalled.is_set()
    assert await asyncio.to_thread(server.connection_lost.wait, 5)
    server.release()
    if stage != "data":
        assert server.received == []


async def test_an_unknown_outcome_is_resent_once_and_then_given_up_on(
    notifier_db, migrator, bus, recording_sender, log_entries
):
    await insert_notification(migrator)
    recording_sender.fail_with = SmtpDeliveryError("TimeoutError", outcome_unknown=True)
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "pending" and "may have been delivered" in row["last_error"]
    await deliver_pending(
        notifier_db, recording_sender, OWNER, bus
    )  # the one resend, unknown again
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "failed" and row["attempts"] == 2
    assert "may have been delivered" in row["last_error"]
    ((_, first), (_, second)) = await event_types(migrator, "notification.failed")
    assert (first["final"], second["final"]) == (False, True)
    recording_sender.fail_with = None
    assert await deliver_pending(notifier_db, recording_sender, OWNER, bus) == 0


async def test_an_unknown_outcome_then_a_success_is_sent(
    notifier_db, migrator, bus, recording_sender
):
    await insert_notification(migrator)
    recording_sender.fail_with = SmtpDeliveryError("TimeoutError", outcome_unknown=True)
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    recording_sender.fail_with = None
    assert await deliver_pending(notifier_db, recording_sender, OWNER, bus) == 1
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "sent" and row["attempts"] == 2


async def test_the_unknown_outcome_is_remembered_across_a_known_failure(
    notifier_db, migrator, bus, recording_sender
):
    await insert_notification(migrator)
    recording_sender.fail_with = SmtpDeliveryError("TimeoutError", outcome_unknown=True)
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    recording_sender.fail_with = SmtpDeliveryError("SMTPServerDisconnected")
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "pending" and "may have been delivered" in row["last_error"]
    recording_sender.fail_with = SmtpDeliveryError("TimeoutError", outcome_unknown=True)
    await deliver_pending(notifier_db, recording_sender, OWNER, bus)
    (row,) = await notification_rows(notifier_db)
    assert row["delivery_status"] == "failed"


# A wedged holder of the delivery lock is noticed ------------------------------------------


async def hold_lock(db):
    conn = await db.engine.connect()
    await conn.exec_driver_sql(f"SELECT pg_advisory_lock({delivery.DELIVERY_LOCK})")
    return conn


async def test_a_lock_held_too_long_is_logged_and_alerted_once(
    db_as, migrator, bus, recording_sender, log_entries
):
    holder = await hold_lock(db_as("tars_notifier"))
    try:
        other = db_as("tars_notifier")
        for _ in range(3):
            assert (
                await deliver_pending(
                    other, recording_sender, OWNER, bus, lock_warn_after=timedelta(0)
                )
                == 0
            )
        alerts = [p for t, p in await event_types(migrator, "alert.raised")]
        assert [a["kind"] for a in alerts] == ["notifier_delivery_stuck"]
        assert any(e["event"] == "notifier.delivery_stuck" for e in log_entries)
    finally:
        await holder.invalidate()


async def test_a_lock_held_briefly_is_only_noted(
    db_as, migrator, bus, recording_sender, log_entries
):
    holder = await hold_lock(db_as("tars_notifier"))
    try:
        assert await deliver_pending(db_as("tars_notifier"), recording_sender, OWNER, bus) == 0
        assert await event_types(migrator, "alert.raised") == []
        assert not any(e["event"] == "notifier.delivery_stuck" for e in log_entries)
    finally:
        await holder.invalidate()
