"""Each service may do only what its policy says, and the call records which service made it."""

import hashlib
from pathlib import Path

import httpx
import pytest
from sqlalchemy.exc import DBAPIError

from tars.gateway import errors as gerr
from tars.gateway.app import create_app
from tars.gateway.client import GatewayClient
from tars.gateway.config import load_alias_table
from tars.gateway.policy import ServicePolicy, ServicePolicyError, load_service_policies
from tars.gateway.schemas import EmbedRequest
from tars.ledger.budget import load_budget_config
from tars.ledger.recorder import LlmCallRecord, record_call
from tests.gateway.helpers import all_calls, req, reservations, result

REPO = Path(__file__).resolve().parents[2]
ALIAS_ENV = {
    "TARS_LOCAL_FAST_MODEL": "m", "TARS_LOCAL_FAST_URL": "http://127.0.0.1:1",
    "TARS_LOCAL_EMBED_MODEL": "m", "TARS_LOCAL_EMBED_URL": "http://127.0.0.1:2",
    "TARS_LOCAL_RERANK_MODEL": "m", "TARS_LOCAL_RERANK_URL": "http://127.0.0.1:3",
}  # fmt: skip


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


POLICIES = {
    "narrow": ServicePolicy("narrow", ("core.smoke",), frozenset({"fix-cheap"}), False, False),
    "wide": ServicePolicy(
        "wide", ("core.",), frozenset({"fix-cheap", "triage-local", "embed"}), True, True
    ),
}
TOKENS = {name: digest(f"token-{name}") for name in POLICIES}


def client_for(gw, name: str) -> tuple[httpx.AsyncClient, GatewayClient]:
    app = create_app(gw, TOKENS, POLICIES)
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test")
    return http, GatewayClient("http://gateway.test", f"token-{name}", http=http)


BODY = {
    "purpose": "core.smoke",
    "alias": "fix-cheap",
    "messages": [{"role": "user", "content": "hi"}],
    "max_cost_usd": "0.5",
    "max_tokens": 100,
}


# ---- the committed file and the loader


def test_the_committed_policies_load_against_the_real_configuration():
    budget = load_budget_config(REPO / "config/budget.yaml")
    aliases = load_alias_table(REPO / "config/model_aliases.yaml", ALIAS_ENV)
    policies = load_service_policies(REPO / "config/gateway_services.yaml", budget, aliases)
    assert set(policies) == {"core", "autopilot", "sandbox", "trader", "evals", "experiments"}
    assert policies["sandbox"].purpose_prefixes == ("sandbox.passthrough",)
    assert policies["sandbox"].aliases == {"fix-cheap", "fix-strong"}
    assert policies["core"].aliases == frozenset(aliases.targets)
    assert not any(p.allow_upper_tier for p in policies.values())
    assert {n for n, p in policies.items() if p.may_register_prompts} == {
        "core", "autopilot", "trader",
    }  # fmt: skip


GOOD = """\
version: "1"
services:
  core:
    purpose_prefixes: ["core."]
    aliases: all
    allow_upper_tier: false
    may_register_prompts: true
"""


def load(tmp_path, text: str):
    path = tmp_path / "services.yaml"
    path.write_text(text)
    budget = load_budget_config(REPO / "config/budget.yaml")
    aliases = load_alias_table(REPO / "config/model_aliases.yaml", ALIAS_ENV)
    return load_service_policies(path, budget, aliases)


def test_the_loader_accepts_a_good_file(tmp_path):
    assert set(load(tmp_path, GOOD)) == {"core"}


@pytest.mark.parametrize(
    "edit",
    [
        lambda t: t.replace("  core:\n", "  core:\n    purpose_prefixes: [\"core.\"]\n", 1),
        lambda t: t.replace("true\n", "true\n    surprise: 1\n"),
        lambda t: t.replace('["core."]', "[]"),
        lambda t: t.replace('["core."]', '[""]'),
        lambda t: t.replace('["core."]', '["nonsense."]'),
        lambda t: t.replace('["core."]', '["cor"]'),
        lambda t: t.replace("aliases: all", "aliases: [nope]"),
        lambda t: t.replace("aliases: all", "aliases: []"),
        lambda t: t.replace("aliases: all", "aliases: some"),
        lambda t: t.replace("allow_upper_tier: false", "allow_upper_tier: 0"),
        lambda t: t.replace("  core:", "  Core:"),
        lambda t: t.replace("  core:", "  " + "c" * 33 + ":"),
        lambda t: t.replace("  core:", "  core_x:"),
        lambda t: t.replace("    may_register_prompts: true\n", ""),
        lambda t: t + "extra: 1\n",
    ],
    ids=[
        "duplicate-key", "unknown-key", "no-prefixes", "empty-prefix", "no-budget-line",
        "short-prefix", "unknown-alias", "no-aliases", "bad-alias-word", "non-bool",
        "uppercase-name", "long-name", "underscore-name", "missing-field", "unknown-top",
    ],
)  # fmt: skip
def test_the_loader_refuses_a_bad_file(tmp_path, edit):
    text = edit(GOOD)
    assert text != GOOD  # the edit applied
    with pytest.raises(ServicePolicyError):
        load(tmp_path, text)


# ---- enforcement over HTTP


async def test_a_token_without_a_policy_is_refused_at_construction(gw):
    with pytest.raises(gerr.GatewayConfigError):
        create_app(gw, {**TOKENS, "ghost": digest("x")}, POLICIES)


@pytest.mark.parametrize(
    ("service", "patch"),
    [
        ("narrow", {"purpose": "core.other"}),
        ("narrow", {"purpose": "autopilot.fix"}),
        ("narrow", {"alias": "triage-local"}),
        ("narrow", {"allow_upper_tier": True}),
        ("wide", {"purpose": "trader.x"}),
        ("wide", {"alias": "fix-strong"}),
        ("wide", {"alias": "rerank"}),
    ],
)
async def test_a_call_outside_the_policy_is_forbidden_and_touches_nothing(
    gw, fake, local_server, gw_db, service, patch
):
    http, _ = client_for(gw, service)
    async with http:
        r = await http.post(
            "/v1/calls",
            json={**BODY, **patch},
            headers={"Authorization": f"Bearer token-{service}"},
        )
    assert r.status_code == 403
    assert r.json() == {"error": {"code": "forbidden", "detail": {"retryable": False}}}
    assert fake.requests == [] and local_server.requests == []
    assert await reservations(gw_db) == [] and await all_calls(gw_db) == []


async def test_the_upper_tier_flag_is_honoured_only_where_permitted(gw, fake):
    fake.script = [result("x")]
    http, client = client_for(gw, "wide")
    async with http:
        out = await client.call(
            req(allow_upper_tier=True, messages=[{"role": "user", "content": "hi"}])
        )
    assert out.text == "x"


async def test_embedding_and_prompt_requests_are_checked_too(gw, local_server, gw_db):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(gw, TOKENS, POLICIES)),
        base_url="http://gateway.test",
    ) as http:

        def post(path, service, body):
            return http.post(path, json=body, headers={"Authorization": f"Bearer token-{service}"})

        emb = {"purpose": "core.smoke", "alias": "embed", "texts": ["a", "b"]}
        assert (await post("/v1/embeddings", "narrow", emb)).status_code == 403  # alias
        assert (await post("/v1/embeddings", "wide", {**emb, "purpose": "x.y"})).status_code == 403
        assert (await post("/v1/embeddings", "wide", emb)).status_code == 200
        prompt = {"purpose": "core.smoke", "text": "You are a test.\n"}
        assert (await post("/v1/prompts", "narrow", prompt)).status_code == 403  # not permitted
        assert (
            await post("/v1/prompts", "wide", {**prompt, "purpose": "trader.x"})
        ).status_code == 403
        assert (await post("/v1/prompts", "wide", prompt)).status_code == 200
    assert len(local_server.requests) == 1


async def test_an_allowed_call_records_the_service_on_the_row_and_the_event(gw, fake, gw_db, db_as):
    from tars.core.events_query import events_after

    fake.script = [result("x")]
    http, client = client_for(gw, "wide")
    async with http:
        out = await client.call(req())
    (row,) = await all_calls(gw_db)
    assert row.id == out.call_id and row.service == "wide"
    (event,) = [
        e for _, e in await events_after(db_as("tars_readapi"), 0) if e.type == "llm.call_recorded"
    ]
    assert event.payload["service"] == "wide"


async def test_an_embedding_records_its_service(gw, gw_db):
    out = await gw.embed(
        EmbedRequest(purpose="core.smoke", alias="embed", texts=["a", "b"]), service="wide"
    )
    (row,) = await all_calls(gw_db)
    assert row.id == out.call_id and row.service == "wide"


# ---- in-process callers and the stored name


async def test_an_in_process_call_has_no_service(gw, fake, gw_db):
    fake.script = [result("x")]
    await gw.call(req())
    assert (await all_calls(gw_db))[0].service is None


@pytest.mark.parametrize("name", ["Core", "a" * 33, "a_b", "", "a b", "é"])
async def test_a_service_name_must_be_a_valid_identifier(gw, fake, name):
    with pytest.raises(gerr.InvalidRequest):
        await gw.call(req(), service=name)
    assert fake.requests == []


async def test_the_database_refuses_a_malformed_service_name(gw_db):
    row = LlmCallRecord(
        purpose="core.smoke", provider="fake", model="m", usd=0, price_version=None,
        trace_id="0" * 32, status="ok", service="Not Valid",
    )  # fmt: skip
    from decimal import Decimal

    row = LlmCallRecord(**{**row.__dict__, "usd": Decimal(0)})
    with pytest.raises(DBAPIError):
        await record_call(gw_db, row)
