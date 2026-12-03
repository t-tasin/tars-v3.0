# notifier

## Purpose

Sends notifications from the platform to the owner by email: the credit warnings recorded
by the credit monitor, and every alert raised by any producer. It reads and writes the
`notifications` table; it never changes a limit or a budget.

Process: `tars-notifier`. Database role: `tars_notifier` (reads and appends `events`, never changes
or deletes one; inserts and reads `notifications`; updates only its delivery columns). `tars-notifier send-test` sends one
test message and exits 0 only when the mail server accepted it; it is the deploy check for
the mail settings.

## Files

- `render.py`: a `notifications` row to a plain-text email. Money and dates are formatted
  from the payload. Anything that comes from an event is cut to one line of printable text
  first, so it cannot add a mail header or forge a line of the message.
- `delivery.py`: `relay_alerts` (events to rows) and `deliver_pending` (rows to mail).
- `smtp.py`: `SmtpSender`. Errors carry the class name and the SMTP reply code only.
- `main.py`: settings, the 30-second loop and the `send-test` command.

## Settings

Server configuration only (the process's environment file), never the repository:
`TARS_DATABASE_DSN`, `TARS_REDIS_URL`, `TARS_SMTP_HOST`, `TARS_SMTP_PORT` (587),
`TARS_SMTP_USERNAME`, `TARS_SMTP_PASSWORD`, `TARS_SMTP_STARTTLS` (true),
`TARS_SMTP_IMPLICIT_TLS` (false; true for port 465 style), `TARS_BUDGET_PATH` (only for the
order of budget lines in a warning),
`TARS_MAIL_FROM`, `TARS_OWNER_EMAIL`. A failure to load them names the variables, never
their values.

## Delivery rules

- A login is sent only over verified TLS (implicit TLS or STARTTLS, certificate and host name
  checked). A connection without TLS is allowed only without credentials and only to a
  loopback host (for tests); settings that say otherwise are refused at start. Every send has
  an overall deadline.
- Alert events are read with `type = 'alert.raised'` (index on `events (type, seq)`). One row
  per event: the unique `source_event_seq` makes a restart, or two runs at once, insert
  nothing twice. The position is the highest `source_event_seq` in the table, so unrelated
  events never move it. It relies on the event bus committing events in sequence order, as
  the bus guarantees; an event inserted by other means could be missed. No throttling.
- One delivery run at a time: a session-level advisory lock (key `DELIVERY_LOCK`, distinct
  from the event-append lock and the credit monitor's name-hashed locks) is taken for the run.
  It belongs to the database session, so a crashed instance never blocks delivery.
- A send is counted (`attempts`) before it is made. A failure stores a redacted `last_error`,
  logs `notifier.send_failed` and emits `notification.failed`; the fifth failed attempt sets
  `failed`, as does a row whose attempts ran out without an outcome (also logged and
  announced). A failure of the mail server ends the run, so an outage uses one attempt per
  run; a message the server refuses for its own content fails alone.
- A send that passes its deadline is stopped for good: the connection actually in use (also
  after STARTTLS) is closed and the worker checks a cancel flag between steps, so it cannot
  finish the send later. If the message data was already on the wire when a send ended without
  the server's answer, the outcome is unknown: the row's `last_error` says an earlier attempt
  may have been delivered, the message is resent at most once, and a second unknown outcome
  closes the row as failed (with the usual event).
- A run that finds the delivery lock held for over ten minutes logs `notifier.delivery_stuck`
  and raises one `alert.raised` (`notifier_delivery_stuck`) a day. The holder's start is read
  from `pg_stat_activity`, which shows the notifier's own sessions to its role.
- The message is the server's once it has accepted it: an error while saying goodbye does not
  make the send a failure.
- At least once: if the process dies after the mail server accepted a message and before the
  row is marked sent, that message is sent again after the restart. The attempt limit bounds
  how often.
- Alert payloads are bounded before redaction by dropping whole items (depth 4, 20 items per
  container, 40 fields, 500 values, 20,000 characters in all) and never by cutting a value: a
  string over 2,000 characters, or a key over 200, is withheld whole with a marker, so a secret
  is never shown in part. Only redacted text is shortened for display.
- Order: credit warnings by threshold, then alerts by event sequence.

## Events in

- `alert.raised` (any producer): becomes one notification row (`kind` is `alert:` plus the
  payload's `kind`) and one email. Named templates exist for `reconciliation_gap`,
  `orphaned_reservation`, `provider_budget_exhausted`, `provider_key_rejected`,
  `reconciliation_unavailable`, `spend_outside_tars_workspace`, `backup_copy_failed` and
  `cycle_boundary_unconfirmed`; any other kind gets a generic template listing the payload
  fields after redaction.
- Rows of kind `credit_threshold` written by the credit monitor (not events): one email each.

## Events out

- `notification.failed`: a send failed. Payload: `notification_id`, `kind`, `attempts`,
  `final`, `error`. The row and the `notifier.send_failed` log line are written first; if
  publishing fails it is logged as `notifier.event_not_published` and nothing else is lost.
