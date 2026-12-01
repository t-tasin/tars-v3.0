# readapi

## Purpose

Read-only interface for inspecting platform state: runs and their stages, model calls and costs, the current budget cycle, experiments, approvals, control state, the metric views, and a live, replayable stream of events. It connects as the read-only database role, every response is redacted again on the way out, and every route needs a bearer client token (the app is given the SHA-256 of each client's token, never the token). It binds to `127.0.0.1` unless a wider address is chosen explicitly.

## Events in

- Every event on the bus, as a wake-up only. The stream reads event content from the `events` table, never from Redis, and also checks the table on a timer, so an event is delivered even if the live bus was down.

## Events out

none (the service writes nothing). It re-serves every stored event on `GET /v1/stream` as one Server-Sent Events message per event:

- `id: <seq>`, `event: <type>`, `data: {"v":1,"seq":…,"id":…,"type":…,"source":…,"run_id":…,"trace_id":…,"created_at":…,"payload":{…}}`
- Reconnecting with `Last-Event-ID: n` replays everything after `n` from the table, then continues live: no gap, no duplicate. Without the header the stream starts from now. `?run_id=` limits it to one run.
- A comment line (`: heartbeat`) is sent when the stream has been idle for 15 seconds.

## Endpoints

`GET /v1/runs`, `/v1/runs/{id}`, `/v1/runs/{id}/stages`, `/v1/costs/calls`, `/v1/budgets/current`, `/v1/experiments`, `/v1/experiments/{id}/results`, `/v1/approvals`, `/v1/control/state`, `/v1/metrics/{name}`, `/v1/stream`. Money is a decimal string, timestamps are ISO 8601 in UTC, field names are snake_case.

## Metrics

Each metric is one database view, created by a migration and granted to the read role only. `metrics.py` is the only Python module that names the views; `GET /v1/metrics/{name}` serves exactly the names registered there, and accepts `?day=YYYY-MM-DD` for the metrics that are reported per day.
