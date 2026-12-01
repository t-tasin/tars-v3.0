# notifier

## Purpose

Sends notifications from the platform to the owner by email: the credit warnings recorded
by the credit monitor, and every alert raised by any producer. It reads and writes the
`notifications` table; it never changes a limit or a budget.

Process: `tars-notifier`. Database role: `tars_notifier` (reads `events`; inserts and reads
`notifications`; updates only its delivery columns). `tars-notifier send-test` sends one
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
`TARS_MAIL_FROM`, `TARS_OWNER_EMAIL`. A failure to load them names the variables, never
their values.

## Delivery rules

- One row per `alert.raised` event: the unique `source_event_seq` makes a restart, or two
  runs at once, insert nothing twice. The position is the highest `source_event_seq` in the
  table. No throttling.
- A send is counted (`attempts`) before it is made. A failure stores a redacted `last_error`,
  logs `notifier.send_failed` and emits `notification.failed`; the fifth failed attempt sets
  `failed`. A failed send ends that run, so a mail outage uses one attempt per run.
- At least once: if the process dies after the mail server accepted a message and before the
  row is marked sent, that message is sent again after the restart. The attempt limit bounds
  how often.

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
  `final`, `error`. The notifier's database role cannot append to `events` today, so the
  event is published on a best-effort basis: a refusal is logged as
  `notifier.event_not_published`, and the row and the `notifier.send_failed` log line still
  record the failure.
