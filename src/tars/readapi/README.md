# readapi

## Purpose

Read-only interface for inspecting platform state: runs and their stages, model calls and costs, the current budget cycle, experiments, approvals, control state, the metric views, and a live, replayable stream of events. It connects as the read-only database role, every response is redacted again on the way out, and every route needs a bearer client token (the app is given the SHA-256 of each client's token, never the token). It binds to `127.0.0.1` unless a wider address is chosen explicitly.

## Events in

- Every event on the bus, as a wake-up only. One listener per process (not per stream) turns each message into a wake-up flag for all open streams and loads no rows. Each stream reads event content from the `events` table on its own cursor, never from Redis, and also checks the table on a timer and on every listener retry, so an event is delivered even if the live bus was down. When the bus goes down the service logs one warning, and one note when it is back.

## Events out

none (the service writes nothing). It re-serves every stored event on `GET /v1/stream` as one Server-Sent Events message per event:

- `id: <seq>`, `event: <type>`, `data: {"v":1,"seq":…,"id":…,"type":…,"source":…,"run_id":…,"trace_id":…,"created_at":…,"payload":{…}}`
- Reconnecting with `Last-Event-ID: n` replays everything after `n` from the table, then continues live: no gap, no duplicate. Without the header the stream starts from now. `?run_id=` limits it to one run.
- A `Last-Event-ID` ahead of the end of the log (for example after the table was reset) is refused with `409` and `{"error": "last_event_id_ahead_of_log"}`: the client should reload its state and connect again without the header. A value that is not a sequence number (or does not fit 63 bits) is `400` `invalid_last_event_id`.
- The `event:` line is redacted and limited to letters, digits, `.`, `_` and `-`, so an event type cannot add fields to the stream.
- At most 100 streams are open at once (`max_streams`); beyond that the answer is `503` `too_many_streams` with a `Retry-After` header. One client (the authenticated client name) may hold at most 10 (`max_streams_per_client`); beyond that the answer is `429` `too_many_streams_for_client`.
- A stream is ended by the server after one hour (`max_stream_s`, `MAX_STREAM_LIFETIME_S`), once everything already written has been sent, or after the page being sent if the client is still catching up on a backlog. The client reconnects with `Last-Event-ID` and loses nothing. A slot is given back however a request ends, including cancellation.
- `data.type` is the exact event type. The `event:` name is a sanitised label (redacted, other characters become `_`, at most 128 characters), so two different types can share one label; dispatch on `data.type` when it matters.
- If the listener task ends for any reason the hub logs it once and starts a new one.
- A comment line (`: heartbeat`) is sent when the stream has been idle for 15 seconds.

## Endpoints

`GET /v1/runs`, `/v1/runs/{id}`, `/v1/runs/{id}/stages`, `/v1/costs/calls`, `/v1/budgets/current`, `/v1/experiments`, `/v1/experiments/{id}/results`, `/v1/approvals`, `/v1/control/state`, `/v1/metrics/{name}`, `/v1/stream`. Money is a decimal string, timestamps are ISO 8601 in UTC, field names are snake_case. List endpoints are bounded (`limit` 1 to 5000); the stage and result lists also take `offset` so large sets stay reachable.

Error bodies are fixed codes: `{"error": "<code>"}`, and for invalid parameters `{"error": "invalid_request", "parameters": [{"in", "name", "code"}]}`. They never repeat what the client sent. Paths are never redirected: a trailing slash or any unknown path is `404` `not_found` behind the token check (`401` without a token). A framework-level log of an unhandled exception is outside this service's control and may contain the exception text. `/v1/budgets/current` reads everything in one read-only repeatable-read transaction, so its figures come from one snapshot.

`create_app` takes `client_tokens` as client name to the SHA-256 (hex) of the client's token, never the token itself; a plain token is refused on every request.

## Metrics

Each metric is one database view, created by a migration and granted to the read role only. `metrics.py` is the only Python module that names the views; `GET /v1/metrics/{name}` serves exactly the names registered there, and accepts `?day=YYYY-MM-DD` for the metrics that are reported per day.

## Reading the reconciliation metric

`ledger_provider_delta` has net figures (`delta`, `delta_ratio`: totals over workspaces for the day and model, so opposite gaps can cancel) and gross figures (`gross_delta`, the sum of each workspace row's absolute gap, and `gross_delta_ratio`). A ratio that is NULL means the provider total is zero while the gap is not: that is a breach and must never be read as "no data".
