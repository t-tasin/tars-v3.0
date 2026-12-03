from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from tars.readapi.metrics import METRICS
from tests.db.helpers import InsufficientPrivilege, execute
from tests.repo import SRC, files_containing

D = Decimal
NAMES = {
    "cost_by_line_cycle",
    "cost_by_purpose_day",
    "cache_hit_share",
    "ledger_provider_delta",
    "grounding_rejection",
    "local_speed",
}
DAY = datetime(2031, 3, 10, 12, tzinfo=UTC)
NEXT_DAY = datetime(2031, 3, 11, 0, 30, tzinfo=UTC)


async def _call(db, *, purpose="autopilot.draft", model="m1", provider="anthropic", at=DAY, **kw):
    cols = {
        "tokens_in": 0, "tokens_out": 0, "cache_write": 0, "cache_read": 0, "usd": D("0"),
        "latency_ms": None, "tokens_per_second": None,
    }  # fmt: skip
    cols.update(kw)
    await execute(
        db,
        "INSERT INTO llm_calls(id, purpose, provider, model, tokens_in, tokens_out, cache_write,"
        " cache_read, usd, latency_ms, tokens_per_second, price_version, trace_id, status,"
        " created_at) VALUES (:id, :purpose, :provider, :model, :tokens_in, :tokens_out,"
        " :cache_write, :cache_read, :usd, :latency_ms, :tokens_per_second, 'p1', :tr, 'ok', :at)",
        id=uuid4(), purpose=purpose, provider=provider, model=model, at=at, tr="d" * 32, **cols,
    )  # fmt: skip


def test_registry_lists_the_first_views():
    assert set(METRICS) == NAMES
    assert all(view == f"metric_{name}" for name, view in METRICS.items())


def test_view_names_appear_only_in_metrics_module():  # OBS-09
    assert files_containing(SRC, "metric_") == {SRC / "tars/readapi/metrics.py"}


async def test_metric_endpoint_reads_only_registered_views(client):  # OBS-09
    assert (await client.get("/v1/metrics/not_a_metric")).status_code == 404
    assert (await client.get("/v1/metrics/metric_cost_by_purpose_day")).status_code == 404
    assert (await client.get("/v1/metrics/runs")).status_code == 404
    assert (await client.get("/v1/metrics/pg_user")).status_code == 404
    assert (await client.get("/v1/metrics/cost_by_purpose_day; DROP TABLE runs")).status_code == 404


async def test_every_registered_view_is_queryable_by_the_read_api(client, seeded):  # OBS-09
    for name in NAMES:
        response = await client.get(f"/v1/metrics/{name}")
        assert response.status_code == 200, name
        assert isinstance(response.json()["items"], list)


async def test_cache_hit_share_view_matches_hand_computation(client, migrator):  # OBS-09
    # day 1, model m1: reads 150 + 50, plain input 100 + 100, cache writes 50 + 50
    #   share = 200 / (200 + 200 + 100) = 0.4
    await _call(migrator, tokens_in=100, cache_write=50, cache_read=150)
    await _call(migrator, tokens_in=100, cache_write=50, cache_read=50)
    # day 1, model m2: nothing cached
    await _call(migrator, model="m2", tokens_in=300)
    # day 2, model m1: only reads
    await _call(migrator, at=NEXT_DAY, cache_read=30)
    items = (await client.get("/v1/metrics/cache_hit_share")).json()["items"]
    shares = {(i["day"], i["model"]): D(i["cache_hit_share"]) for i in items}
    assert shares == {
        ("2031-03-10", "m1"): D("0.4"),
        ("2031-03-10", "m2"): D("0"),
        ("2031-03-11", "m1"): D("1"),
    }


async def test_cache_hit_share_is_null_when_nothing_was_read_or_sent(client, migrator):
    await _call(migrator)
    (item,) = (await client.get("/v1/metrics/cache_hit_share")).json()["items"]
    assert item["cache_hit_share"] is None


async def test_cost_by_purpose_day_sums_calls(client, migrator):
    await _call(migrator, tokens_in=10, tokens_out=1, usd=D("0.100000"))
    await _call(migrator, tokens_in=20, tokens_out=2, usd=D("0.250000"))
    await _call(migrator, purpose="triage.classify", tokens_in=5, usd=D("0.010000"))
    await _call(migrator, at=NEXT_DAY, usd=D("1"))
    items = (
        await client.get("/v1/metrics/cost_by_purpose_day", params={"day": "2031-03-10"})
    ).json()["items"]
    by_purpose = {i["purpose"]: i for i in items}
    assert set(by_purpose) == {"autopilot.draft", "triage.classify"}
    draft = by_purpose["autopilot.draft"]
    assert (draft["calls"], draft["usd"], draft["tokens_in"], draft["tokens_out"]) == (
        2, "0.350000", 30, 3,
    )  # fmt: skip
    assert (draft["provider"], draft["model"], draft["day"]) == ("anthropic", "m1", "2031-03-10")
    everything = (await client.get("/v1/metrics/cost_by_purpose_day")).json()["items"]
    assert len(everything) == 3


async def test_cost_by_line_cycle(client, migrator, seeded_cycle):
    from tests.ledger.helpers import set_effective_spend

    await set_effective_spend(migrator, D("4"), DAY)
    items = (await client.get("/v1/metrics/cost_by_line_cycle")).json()["items"]
    by_line = {i["line"]: i for i in items}
    assert set(by_line) == {"experiments", "autopilot", "agents"}
    agents = by_line["agents"]
    assert agents["cycle_start"] == "2031-03-02T00:00:00+00:00"
    assert agents["cycle_end"] == "2031-04-05T00:00:00+00:00"
    assert (agents["confirmed"], agents["cap"], agents["reserved"], agents["spent"]) == (
        True, "45.000000", "0.000000", "4.000000",
    )  # fmt: skip


async def test_ledger_provider_delta_adds_workspaces_per_day_and_model(client, migrator):
    from tests.ledger.helpers import insert_reconciliation

    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "9.00", "10.00", "w1")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "0.00", "0.00", "w2")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m2", "0.00", "0.00", "w1")
    await insert_reconciliation(migrator, date(2031, 3, 11), "m1", "5.00", "5.00", "w1")
    items = (
        await client.get("/v1/metrics/ledger_provider_delta", params={"day": "2031-03-10"})
    ).json()["items"]
    by_model = {i["model"]: i for i in items}
    m1 = by_model["m1"]
    assert (m1["ledger_usd"], m1["provider_usd"], m1["delta"]) == (
        "9.000000",
        "10.000000",
        "1.000000",
    )
    assert D(m1["delta_ratio"]) == D("0.1")
    assert m1["settled"] is False and m1["revisions"] == 0
    assert D(by_model["m2"]["delta_ratio"]) == 0


async def test_ledger_provider_delta_settled_only_when_every_workspace_row_is(client, migrator):
    from tests.ledger.helpers import insert_reconciliation

    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "1", "1", "w1")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "1", "1", "w2")
    await execute(
        migrator, "UPDATE usage_reconciliations SET settled = true WHERE workspace_id='w1'"
    )
    (item,) = (await client.get("/v1/metrics/ledger_provider_delta")).json()["items"]
    assert item["settled"] is False
    await execute(migrator, "UPDATE usage_reconciliations SET settled = true")
    (item,) = (await client.get("/v1/metrics/ledger_provider_delta")).json()["items"]
    assert item["settled"] is True


async def test_grounding_rejection_share(client, migrator):
    for passed in (True, True, True, False):
        await execute(
            migrator,
            "INSERT INTO grounding_checks(output_ref, check_type, passed, created_at)"
            " VALUES ('o', 'citation', :p, :t)",
            p=passed,
            t=DAY,
        )
    await execute(
        migrator,
        "INSERT INTO grounding_checks(output_ref, check_type, passed, created_at)"
        " VALUES ('o', 'number', false, :t)",
        t=DAY,
    )
    items = (await client.get("/v1/metrics/grounding_rejection")).json()["items"]
    by_type = {i["check_type"]: i for i in items}
    assert (by_type["citation"]["checks"], by_type["citation"]["rejected"]) == (4, 1)
    assert D(by_type["citation"]["rejection_share"]) == D("0.25")
    assert D(by_type["number"]["rejection_share"]) == 1
    assert by_type["citation"]["day"] == "2031-03-10"


async def test_local_speed_medians_only_count_calls_with_a_speed(client, migrator):
    for tps, latency in ((10.0, 100), (20.0, 300), (40.0, 200)):
        await _call(
            migrator,
            provider="llamacpp",
            model="local-a",
            tokens_per_second=tps,
            latency_ms=latency,
        )
    await _call(migrator)  # a paid call has no speed: not counted
    (item,) = (await client.get("/v1/metrics/local_speed")).json()["items"]
    assert (item["day"], item["model"], item["calls"]) == ("2031-03-10", "local-a", 3)
    assert float(item["median_tokens_per_second"]) == 20.0
    assert float(item["median_latency_ms"]) == 200.0


async def test_day_filter_rejected_for_views_without_a_day(client):
    response = await client.get("/v1/metrics/cost_by_line_cycle", params={"day": "2031-03-10"})
    assert response.status_code == 400


async def test_day_filter_must_be_a_date(client):
    assert (
        await client.get("/v1/metrics/cost_by_purpose_day", params={"day": "x"})
    ).status_code == 422
    assert (
        await client.get("/v1/metrics/cost_by_purpose_day", params={"day": "2031-03-10T00:00"})
    ).status_code == 422


async def test_only_the_read_role_may_select_the_views(db_as):  # OBS-09
    reader = db_as("tars_readapi")
    for view in METRICS.values():
        await execute(reader, f"SELECT * FROM {view}")
    for role in ("tars_gateway", "tars_pipeline", "tars_notifier", "tars_evals", "tars_creditmon"):
        for view in METRICS.values():
            with pytest.raises(InsufficientPrivilege):
                await execute(db_as(role), f"SELECT * FROM {view}")


async def test_the_read_role_holds_only_select_on_the_views(migrator):
    for view in METRICS.values():
        for privilege in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER"):
            ((held,),) = await execute(
                migrator,
                "SELECT has_table_privilege('tars_readapi', :v, :p)",
                v=view,
                p=privilege,
            )
            assert held is False, (view, privilege)


async def test_cache_hit_share_counts_one_hour_cache_writes_as_input(client, migrator):
    # reads 100; plain input 100; 5-minute writes 0; 1-hour writes 200 => 100 / 400
    await _call(migrator, tokens_in=100, cache_read=100)
    await execute(migrator, "UPDATE llm_calls SET cache_write_1h = 200")
    (item,) = (await client.get("/v1/metrics/cache_hit_share")).json()["items"]
    assert D(item["cache_hit_share"]) == D("0.25")


async def test_opposite_gaps_in_two_workspaces_do_not_cancel_in_the_gross_figures(client, migrator):
    from tests.ledger.helpers import insert_reconciliation

    # w1: ledger 10, provider 5 (delta -5); w2: ledger 0, provider 5 (delta +5)
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "10", "5", "w1")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m1", "0", "5", "w2")
    (item,) = (await client.get("/v1/metrics/ledger_provider_delta")).json()["items"]
    # the net columns keep their meaning: totals over workspaces, where gaps can cancel
    assert (item["ledger_usd"], item["provider_usd"], item["delta"]) == (
        "10.000000", "10.000000", "0.000000",
    )  # fmt: skip
    assert D(item["delta_ratio"]) == 0
    # the gross columns show both gaps
    assert item["gross_delta"] == "10.000000"
    assert D(item["gross_delta_ratio"]) == 1


async def test_a_zero_provider_total_with_spend_in_the_ledger_has_a_null_ratio(client, migrator):
    from tests.ledger.helpers import insert_reconciliation

    await insert_reconciliation(migrator, date(2031, 3, 10), "m2", "5", "0", "w1")
    await insert_reconciliation(migrator, date(2031, 3, 10), "m3", "0", "0", "w1")
    items = (await client.get("/v1/metrics/ledger_provider_delta")).json()["items"]
    by_model = {i["model"]: i for i in items}
    breach = by_model["m2"]
    assert breach["delta"] == "-5.000000" and breach["gross_delta"] == "5.000000"
    assert breach["delta_ratio"] is None and breach["gross_delta_ratio"] is None
    quiet = by_model["m3"]
    assert D(quiet["delta_ratio"]) == 0 and D(quiet["gross_delta_ratio"]) == 0
