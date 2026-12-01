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
from tars.gateway.service import prompt_digest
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
    assert policies["sandbox"].purposes == ("sandbox.passthrough",)
    sandbox = policies["sandbox"]
    assert sandbox.permits_purpose("sandbox.passthrough")
    assert not sandbox.permits_purpose("sandbox.passthroughX")
    assert not sandbox.permits_purpose("sandbox.passthrough.y")
    assert not sandbox.permits_purpose("sandbox.")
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
    purposes: ["core."]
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
        lambda t: t.replace("  core:\n", "  core:\n    purposes: [\"core.\"]\n", 1),
        lambda t: t.replace("true\n", "true\n    surprise: 1\n"),
        lambda t: t.replace('["core."]', "[]"),
        lambda t: t.replace('["core."]', '[""]'),
        lambda t: t.replace('["core."]', '["nonsense."]'),
        lambda t: t.replace('["core."]', '["cor"]'),
        lambda t: t.replace('["core."]', '["sandbox.passthroughX"]'),
        lambda t: t.replace('["core."]', '["sandbox.passthr"]'),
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
        "short-prefix", "extended-exact-name", "short-exact-name", "unknown-alias",
        "no-aliases", "bad-alias-word", "non-bool",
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


# ---- a stored prompt is usable only under the purpose it was registered for


async def test_in_process_a_prompt_is_refused_under_another_purpose_like_a_missing_one(
    gw, fake, gw_db
):
    h = await gw.register_prompt("core.smoke", "Another product's system prompt.\n")
    with pytest.raises(gerr.PromptNotFound) as wrong:
        await gw.call(req(purpose="core.other", system_prompt_hash=h))
    with pytest.raises(gerr.PromptNotFound) as missing:
        await gw.call(req(purpose="core.other", system_prompt_hash="0" * 64))
    assert wrong.value.detail() == {"prompt_hash": h} and missing.value.code == wrong.value.code
    assert fake.requests == [] and await reservations(gw_db) == [] and await all_calls(gw_db) == []


async def test_the_same_prompt_works_under_its_own_purpose(gw, fake):
    h = await gw.register_prompt("core.smoke", "Own prompt.\n")
    fake.script = [result("x")]
    await gw.call(req(purpose="core.smoke", system_prompt_hash=h))
    assert fake.requests[0].system == "Own prompt.\n"


@pytest.mark.parametrize(
    ("registered", "used", "allowed"),
    [
        ("core.smoke", "core.smoke", True),  # an exact name matches exactly
        ("core.smoke", "core.smoke.deep", False),
        ("core.smoke", "core.smok", False),
        ("core.", "core.smoke", True),  # a key ending in a dot matches by prefix
        ("core.", "core.", True),
        ("core.", "autopilot.fix", False),
        ("core.sm", "core.smoke", False),  # no dot at the end: exact only
    ],
)
async def test_the_purpose_rule_for_prompts_is_exact_or_prefix_with_a_trailing_dot(
    gw, fake, registered, used, allowed
):
    h = await gw.register_prompt(registered, f"prompt for {registered}\n")
    fake.script = [result("x")]
    if allowed:
        await gw.call(req(purpose=used, system_prompt_hash=h))
    else:
        with pytest.raises(gerr.PromptNotFound):
            await gw.call(req(purpose=used, system_prompt_hash=h))


async def test_over_http_a_wrong_purpose_and_a_missing_hash_are_byte_identical(gw, fake, gw_db):
    h = await gw.register_prompt("core.smoke", "Private to core.smoke.\n")
    app = create_app(gw, TOKENS, POLICIES)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as http:
        headers = {"Authorization": "Bearer token-wide"}
        wrong = await http.post(
            "/v1/calls",
            json={**BODY, "purpose": "core.other", "system_prompt_hash": h},
            headers=headers,
        )
        missing = await http.post(
            "/v1/calls",
            json={**BODY, "purpose": "core.other", "system_prompt_hash": "b" * 64},
            headers=headers,
        )
    assert wrong.status_code == missing.status_code == 400
    assert wrong.json()["error"]["code"] == "prompt_not_found"
    # the body names the hash the caller sent, so equal inputs give equal bytes
    swapped = missing.content.replace(b"b" * 64, h.encode())
    assert wrong.content == swapped
    assert fake.requests == [] and await reservations(gw_db) == []


# ---- the purpose is part of a prompt's identity


async def prompt_rows(db) -> list[tuple[str, str]]:
    from sqlalchemy import text

    async with db.session() as s:
        return [
            tuple(r) for r in await s.execute(text("SELECT hash, purpose FROM prompt_versions"))
        ]


async def test_the_same_text_under_two_purposes_is_two_prompts_each_usable_only_under_its_own(
    gw, fake, gw_db
):
    a = await gw.register_prompt("core.smoke", "Shared text.\n")
    b = await gw.register_prompt("core.other", "Shared text.\n")
    assert a != b and len(await prompt_rows(gw_db)) == 2
    fake.script = [result("x"), result("x")]
    await gw.call(req(purpose="core.smoke", system_prompt_hash=a))
    await gw.call(req(purpose="core.other", system_prompt_hash=b))
    for purpose, wrong in (("core.smoke", b), ("core.other", a)):
        with pytest.raises(gerr.PromptNotFound):
            await gw.call(req(purpose=purpose, system_prompt_hash=wrong))


async def test_registering_the_same_pair_twice_is_idempotent(gw, gw_db):
    first = await gw.register_prompt("core.smoke", "Same.\n")
    assert await gw.register_prompt("core.smoke", "Same.\n") == first
    assert await prompt_rows(gw_db) == [(first, "core.smoke")]


def test_a_purpose_and_text_that_could_be_joined_differently_give_different_hashes():
    assert prompt_digest("ab", "c") != prompt_digest("a", "bc")
    assert prompt_digest("a", "b") != prompt_digest("ab", "")
    assert prompt_digest("core.smoke", "t") == prompt_digest("core.smoke", "t")


async def test_the_first_to_register_a_text_cannot_squat_it_for_another_purpose(gw, fake):
    await gw.register_prompt("core.other", "Needed elsewhere.\n")
    mine = await gw.register_prompt("core.smoke", "Needed elsewhere.\n")
    fake.script = [result("x")]
    await gw.call(req(purpose="core.smoke", system_prompt_hash=mine))
    assert fake.requests[0].system == "Needed elsewhere.\n"


SANDBOX = ServicePolicy("sandbox", ("sandbox.passthrough",), frozenset({"fix-cheap"}), False, False)


@pytest.mark.parametrize("purpose", ["sandbox.passthroughX", "sandbox.passthrough.y"])
async def test_a_full_purpose_name_in_a_policy_matches_only_itself(gw, fake, gw_db, purpose):
    app = create_app(gw, {"sandbox": digest("token-sandbox")}, {"sandbox": SANDBOX})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as http:
        r = await http.post(
            "/v1/calls",
            json={**BODY, "purpose": purpose},
            headers={"Authorization": "Bearer token-sandbox"},
        )
    assert r.status_code == 403
    assert fake.requests == [] and await reservations(gw_db) == []


def test_one_rule_matches_a_purpose_against_a_key():
    from tars.ledger.budget import purpose_matches

    assert purpose_matches("core.", "core.smoke") and purpose_matches("core.", "core.")
    assert purpose_matches("sandbox.passthrough", "sandbox.passthrough")
    assert not purpose_matches("sandbox.passthrough", "sandbox.passthroughX")
    assert not purpose_matches("sandbox.passthrough", "sandbox.passthrough.y")
    assert not purpose_matches("core.", "core")
