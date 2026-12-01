# creditmon

## Purpose

Watches the monthly model credit. It compares the cost ledger with the provider's own
daily cost figures, announces when spend crosses a warning threshold, sweeps reservations
whose caller never settled them, and reminds the owner while a new billing cycle is
waiting for confirmation. It never changes a limit and never writes a budget decision: it
only records what it finds and raises events.

Process: `tars-creditmon`. Database role: `tars_creditmon`.

## Files

- `usage_source.py`: the provider's cost report as daily dollar figures. The only code that
  knows the response shape. Needs an Admin key.
- `reconcile.py`: one row per UTC day, model and workspace in `usage_reconciliations`; a day
  is judged only once the provider's data has been refreshed past it and enough time has gone.
- `thresholds.py`: credit warning thresholds (once per cycle) and the cycle-boundary reminder.
- `alerts.py`: raising an alert and keeping a daily reminder from repeating.
- `main.py`: settings, job schedule and process entry point.

## Settings

- `TARS_DATABASE_DSN`, `TARS_REDIS_URL`: connections.
- `TARS_ANTHROPIC_ADMIN_KEY`: optional. Without it reconciliation is not scheduled.
- `TARS_ANTHROPIC_WORKSPACE_ID`: the TARS workspace; required with the key.
- `TARS_BUDGET_PATH`: the budget file.

## Events in

none. The process works from the database and the clock.

## Events out

- `credit.threshold_crossed`: a warning threshold was reached in the charging cycle. Payload
  is the same set of facts stored in the `notifications` row: threshold, cycle start and end,
  whether the cycle is confirmed, spend, credit, daily burn, projected exhaustion date and
  the spend by budget line. Read by the Telegram relay.
- `alert.raised`, with a `kind` in the payload (each becomes one message in the notifier):
  - `reconciliation_gap`: a settled day differs from the provider by more than 2%, or the
    provider shows spend for a model the ledger never saw.
  - `spend_outside_tars_workspace`: the provider shows spend in another workspace of the
    organisation.
  - `provider_negative_amount`: the provider's report holds a negative cost line (a credit or
    adjustment). It is counted as zero everywhere. At most 20 of these per run (largest first),
    each once per exact amount; `provider_negative_amount_summary` covers the rest of that run's
    lines. Its payload is `count`, `total`, `first_day`, `last_day` and `digest` (the first 16
    hex characters of a SHA-256 over the sorted day, workspace, model and amount of the lines
    covered), so a different set of lines with the same count and total is a new summary and an
    identical set is reported once.
  - `creditmon_job_failed`: a scheduled job failed; at most one a day per job.
  - `cycle_boundary_unconfirmed`: the charging cycle ended and the next is not confirmed;
    first sighting, then every 24 hours.
  - `reconciliation_unavailable`: no Admin key, a provider error, a deadline overrun or an
    internal failure (the `reason` says which); at most one a day per reason.
