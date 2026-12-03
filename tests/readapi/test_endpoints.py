import pytest
from sqlalchemy.exc import DBAPIError

from tars.readapi.app import DEFAULT_HOST
from tests.db.helpers import InsufficientPrivilege, execute
from tests.ledger.helpers import count
from tests.readapi.conftest import EXPERIMENT, OTHER_TOKEN, RUN_A, RUN_B, TASK

ENDPOINTS = [
    "/v1/runs",
    f"/v1/runs/{RUN_A}",
    f"/v1/runs/{RUN_A}/stages",
    "/v1/costs/calls",
    "/v1/budgets/current",
    "/v1/experiments",
    f"/v1/experiments/{EXPERIMENT}/results",
    "/v1/approvals",
    "/v1/control/state",
    "/v1/metrics/cost_by_purpose_day",
]


async def test_each_endpoint_returns_seeded_rows(client, seeded):  # OBS-06
    runs = (await client.get("/v1/runs")).json()["items"]
    assert {r["id"] for r in runs} == {str(RUN_A), str(RUN_B)}

    run = (await client.get(f"/v1/runs/{RUN_A}")).json()
    assert (run["agent"], run["status"], run["subject_ref"]) == (
        "autopilot",
        "succeeded",
        "ticket-1",
    )

    stages = (await client.get(f"/v1/runs/{RUN_A}/stages")).json()["items"]
    assert [s["stage"] for s in stages] == ["fetch", "draft"]
    assert stages[1]["status"] == "failed"

    calls = (await client.get("/v1/costs/calls", params={"run_id": str(RUN_A)})).json()["items"]
    assert [c["purpose"] for c in calls] == ["autopilot.draft", "autopilot.review"]

    experiments = (await client.get("/v1/experiments")).json()["items"]
    assert [e["id"] for e in experiments] == [str(EXPERIMENT)]
    results = (await client.get(f"/v1/experiments/{EXPERIMENT}/results")).json()["items"]
    assert [(r["task_id"], r["attempt"], r["outcome"]) for r in results] == [
        (str(TASK), 1, {"passed": True})
    ]

    approvals = (await client.get("/v1/approvals")).json()["items"]
    assert {a["status"] for a in approvals} == {"pending", "granted"}

    state = (await client.get("/v1/control/state")).json()["items"]
    assert [(s["key"], s["value"]) for s in state] == [("kill_switch", {"engaged": False})]

    metric = (await client.get("/v1/metrics/cost_by_purpose_day")).json()["items"]
    assert {m["purpose"] for m in metric} == {"autopilot.draft", "autopilot.review"}


async def test_money_is_a_decimal_string_never_a_float(client, seeded):  # OBS-06
    run = (await client.get(f"/v1/runs/{RUN_A}")).json()
    assert run["total_usd"] == "1.234500"
    calls = (await client.get("/v1/costs/calls")).json()["items"]
    assert {c["usd"] for c in calls} == {"0.500000", "0.050000"}


async def test_timestamps_are_timezone_aware_utc(client, seeded):
    run = (await client.get(f"/v1/runs/{RUN_A}")).json()
    assert run["started_at"] == "2031-03-10T12:00:00+00:00"
    assert run["ended_at"] == "2031-03-11T09:30:00+00:00"


async def test_run_filters_and_limit(client, seeded):
    by_agent = (await client.get("/v1/runs", params={"agent": "triage"})).json()["items"]
    assert [r["id"] for r in by_agent] == [str(RUN_B)]
    by_status = (await client.get("/v1/runs", params={"status": "succeeded"})).json()["items"]
    assert [r["id"] for r in by_status] == [str(RUN_A)]
    limited = (await client.get("/v1/runs", params={"limit": 1})).json()["items"]
    assert [r["id"] for r in limited] == [str(RUN_B)]  # newest first
    assert (await client.get("/v1/runs", params={"limit": 0})).status_code == 422
    assert (await client.get("/v1/runs", params={"limit": 100000})).status_code == 422


async def test_unknown_run_is_404_and_bad_id_is_422(client, seeded):
    missing = "00000000-0000-4000-8000-00000000dead"
    assert (await client.get(f"/v1/runs/{missing}")).status_code == 404
    assert (await client.get(f"/v1/runs/{missing}/stages")).status_code == 404
    assert (await client.get(f"/v1/experiments/{missing}/results")).status_code == 404
    assert (await client.get("/v1/runs/not-a-uuid")).status_code == 422


async def test_cost_calls_since_filter(client, seeded):
    since = "2031-03-11T00:00:00+00:00"
    calls = (await client.get("/v1/costs/calls", params={"since": since})).json()["items"]
    assert [c["purpose"] for c in calls] == ["autopilot.review"]
    assert (
        await client.get("/v1/costs/calls", params={"since": "2031-03-11T00:00:00"})
    ).status_code == 422


async def test_approvals_status_filter(client, seeded):
    items = (await client.get("/v1/approvals", params={"status": "pending"})).json()["items"]
    assert [a["status"] for a in items] == ["pending"]
    assert (await client.get("/v1/approvals", params={"status": "bogus"})).status_code == 422


async def test_every_endpoint_requires_a_known_bearer_token(app, seeded):
    import httpx

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as anon:
        for path in ENDPOINTS:
            assert (await anon.get(path)).status_code == 401, path
            wrong = {"Authorization": f"Bearer {OTHER_TOKEN}"}
            assert (await anon.get(path, headers=wrong)).status_code == 401, path
            malformed = {"Authorization": "Basic abc"}
            assert (await anon.get(path, headers=malformed)).status_code == 401, path
        assert (await anon.get("/v1/stream")).status_code == 401


async def test_response_is_redacted(client, migrator, seeded):  # OBS-06
    secret = "sk-ant-" + "FAKE0123456789abcdef"
    await execute(migrator, "UPDATE runs SET subject_ref = :s WHERE id = :i", s=secret, i=RUN_A)
    await execute(
        migrator,
        "UPDATE eval_results SET outcome = CAST(:o AS jsonb)",
        o='{"note": "' + secret + '"}',
    )
    for path in (f"/v1/runs/{RUN_A}", "/v1/runs", f"/v1/experiments/{EXPERIMENT}/results"):
        text = (await client.get(path)).text
        assert secret not in text, path
        assert "REDACTED" in text, path


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO runs(agent, kind) VALUES ('x', 'y')",
        "UPDATE runs SET status = 'failed'",
        "DELETE FROM runs",
        "UPDATE control_state SET value = '{\"engaged\": true}'",
        "INSERT INTO budget_cap_raises(cycle_start, amount_usd, control_action_id)"
        " VALUES (now(), 1, gen_random_uuid())",
        "TRUNCATE events",
        "CREATE TABLE sneaky (x int)",
        "UPDATE budget_cycles SET confirmed = true",
        "SELECT tars_ensure_cycle()",
    ],
)
async def test_readapi_role_write_refused(db_as, seeded, statement):  # OBS-06
    with pytest.raises((InsufficientPrivilege, DBAPIError)) as caught:
        await execute(db_as("tars_readapi"), statement)
    error = caught.value
    orig = getattr(error, "orig", error)
    assert "permission denied" in str(orig) or isinstance(error, InsufficientPrivilege)


async def test_readapi_role_cannot_read_run_tokens(db_as):
    with pytest.raises(InsufficientPrivilege):
        await execute(db_as("tars_readapi"), "SELECT * FROM run_tokens")


async def test_budgets_current_shows_pending_proposal_and_old_charging_cycle(
    client, seeded_pending_cycle
):
    body = (await client.get("/v1/budgets/current")).json()
    assert body["charging"]["cycle_start"] == "2031-03-02T00:00:00+00:00"
    assert body["charging"]["cycle_end"] == "2031-04-05T00:00:00+00:00"
    assert body["charging"]["confirmed"] is True
    assert body["charging_past_end"] is True
    assert body["pending"] == {
        "cycle_start": "2031-04-05T00:00:00+00:00",
        "cycle_end": "2031-05-05T00:00:00+00:00",
    }


async def test_budgets_current_without_proposal(client, seeded_cycle):
    body = (await client.get("/v1/budgets/current")).json()
    assert body["pending"] is None
    assert body["charging_past_end"] is False  # the fictitious cycle ends in 2031


async def test_budgets_current_reports_spend_hard_stop_and_lines(client, migrator, seeded_cycle):
    from datetime import UTC, datetime
    from decimal import Decimal

    from tests.ledger.helpers import set_effective_spend

    await set_effective_spend(migrator, Decimal("12.5"), datetime(2031, 3, 10, 12, tzinfo=UTC))
    charging = (await client.get("/v1/budgets/current")).json()["charging"]
    assert charging["credit_usd"] == "100.000000"
    assert charging["hard_stop_usd"] == "97.000000"
    assert charging["effective_spend_usd"] == "12.500000"
    lines = {line["line"]: line for line in charging["lines"]}
    assert set(lines) == {"experiments", "autopilot", "agents"}
    assert lines["agents"]["cap_usd"] == "45.000000"
    assert lines["agents"]["spent_usd"] == "12.500000"


async def test_budgets_current_without_any_cycle_is_404(client):
    assert (await client.get("/v1/budgets/current")).status_code == 404


async def test_budgets_current_creates_nothing(client, migrator, seeded_pending_cycle):
    before = await count(migrator, "budget_cycles")
    lines_before = await count(migrator, "budget_lines")
    for _ in range(3):
        assert (await client.get("/v1/budgets/current")).status_code == 200
    assert await count(migrator, "budget_cycles") == before == 2
    assert await count(migrator, "budget_lines") == lines_before


def test_default_bind_address_is_loopback():
    assert DEFAULT_HOST == "127.0.0.1"


async def test_stage_and_result_lists_are_bounded_and_pageable(client, migrator, seeded):
    page = (await client.get(f"/v1/runs/{RUN_A}/stages", params={"limit": 1})).json()["items"]
    rest = (await client.get(f"/v1/runs/{RUN_A}/stages", params={"limit": 1, "offset": 1})).json()[
        "items"
    ]
    assert [s["stage"] for s in page + rest] == ["fetch", "draft"]
    assert (await client.get(f"/v1/runs/{RUN_A}/stages", params={"offset": 5})).json() == {
        "items": []
    }
    for path in (f"/v1/runs/{RUN_A}/stages", f"/v1/experiments/{EXPERIMENT}/results"):
        assert (await client.get(path, params={"limit": 0})).status_code == 422
        assert (await client.get(path, params={"limit": 5001})).status_code == 422
        assert (await client.get(path, params={"offset": -1})).status_code == 422
    first = (await client.get(f"/v1/experiments/{EXPERIMENT}/results", params={"limit": 1})).json()[
        "items"
    ]
    assert len(first) == 1
    beyond = (
        await client.get(f"/v1/experiments/{EXPERIMENT}/results", params={"offset": 1})
    ).json()["items"]
    assert beyond == []


async def test_a_large_stage_list_is_cut_at_the_default_limit(client, migrator, seeded):
    await execute(
        migrator,
        "INSERT INTO run_stages(run_id, stage, status) SELECT :r, 's' || g, 'succeeded'"
        " FROM generate_series(1, 700) g",
        r=RUN_B,
    )
    items = (await client.get(f"/v1/runs/{RUN_B}/stages")).json()["items"]
    assert len(items) == 500
    more = (await client.get(f"/v1/runs/{RUN_B}/stages", params={"limit": 5000})).json()["items"]
    assert len(more) == 700


async def test_budget_snapshot_is_one_read_only_repeatable_read_transaction(
    readapi_db, migrator, seeded_cycle
):
    from tars.readapi.app import read_snapshot

    async with read_snapshot(readapi_db) as session:
        from sqlalchemy import text

        shown = (await session.execute(text("SHOW transaction_isolation"))).scalar_one()
        read_only = (await session.execute(text("SHOW transaction_read_only"))).scalar_one()
        assert (shown, read_only) == ("repeatable read", "on")
        before = (await session.execute(text("SELECT count(*) FROM budget_cycles"))).scalar_one()
        # another connection commits a new cycle while the snapshot is open
        await execute(
            migrator,
            "INSERT INTO budget_cycles(cycle_start, cycle_end, confirmed)"
            " VALUES ('2031-04-05T00:00Z', '2031-05-05T00:00Z', false)",
        )
        after = (await session.execute(text("SELECT count(*) FROM budget_cycles"))).scalar_one()
        assert before == after == 1
        with pytest.raises(DBAPIError):
            await session.execute(text("DELETE FROM runs"))
