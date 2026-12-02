import hashlib
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest

from tars.gateway import errors as gerr
from tars.gateway.app import MAX_BODY_BYTES, create_app
from tars.gateway.client import GatewayClient
from tars.gateway.policy import ServicePolicy
from tars.gateway.schemas import EmbedRequest
from tars.gateway.service import prompt_digest
from tests.gateway.helpers import TRIAGE_SCHEMA, req, result

TOKEN = "service-token-for-tests"
D = Decimal


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Raising:
    """A stand-in gateway whose calls fail with a chosen error."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def call(self, req, **kw):
        raise self.error

    async def embed(self, req, **kw):
        raise self.error

    async def register_prompt(self, purpose, text):
        raise self.error


POLICY = ServicePolicy(
    "svc",
    ("core.", "autopilot."),
    frozenset({"fix-cheap", "fix-strong", "triage-local", "embed"}),
    allow_upper_tier=False,
    may_register_prompts=True,
)


def http_for(gateway) -> httpx.AsyncClient:
    app = create_app(gateway, {"svc": digest(TOKEN)}, {"svc": POLICY})
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test")


@pytest.fixture
async def raw(gw) -> AsyncIterator[httpx.AsyncClient]:
    async with http_for(gw) as client:
        yield client


@pytest.fixture
async def app_client(gw) -> AsyncIterator[GatewayClient]:
    async with http_for(gw) as client:
        yield GatewayClient("http://gateway.test", TOKEN, http=client)


def auth(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


BODY = {
    "purpose": "core.smoke",
    "alias": "fix-cheap",
    "messages": [{"role": "user", "content": "hello"}],
    "max_cost_usd": "0.5",
    "max_tokens": 100,
}


async def test_http_client_maps_402_to_budget_exhausted(app_client, ledger, fake):
    await ledger.reserve(purpose="core.smoke", run_id=None, amount_usd=D("15"))
    with pytest.raises(gerr.BudgetExhausted) as e:
        await app_client.call(req(alias="fix-cheap"))
    assert (e.value.scope, e.value.name) == ("line", "experiments")
    assert e.value.needed_usd > 0 and e.value.available_usd == 0
    assert fake.requests == []


async def test_402_on_the_wire(raw, ledger):
    await ledger.reserve(purpose="core.smoke", run_id=None, amount_usd=D("15"))
    r = await raw.post("/v1/calls", json=BODY, headers=auth())
    assert r.status_code == 402
    assert r.json()["error"]["code"] == "budget_exhausted"
    assert set(r.json()["error"]) == {"code", "detail"}


async def test_unauthenticated_call_refused(raw, app_client, fake):
    for headers in ({}, auth("wrong"), {"Authorization": "Basic abc"}, {"Authorization": "Bearer"}):
        r = await raw.post("/v1/calls", json=BODY, headers=headers)
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthenticated"
        assert r.headers["www-authenticate"] == "Bearer"
    for path in ("/v1/embeddings", "/v1/prompts"):
        assert (await raw.post(path, json={}, headers=auth("wrong"))).status_code == 401
    wrong = GatewayClient("http://gateway.test", "wrong", http=app_client._http)
    with pytest.raises(gerr.Unauthenticated):
        await wrong.call(req())
    assert fake.requests == []


async def test_healthz_needs_no_token(raw):
    r = await raw.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


async def test_a_paid_call_round_trips_with_exact_money(app_client, fake):
    fake.script = [result('{"category":"bug"}', tokens_in=1000, tokens_out=500)]
    out = await app_client.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA))
    assert out.output == {"category": "bug"} and out.usd == D("0.002")
    assert isinstance(out.usd, Decimal) and out.usage.input_tokens == 1000
    assert out.model == "fake-tiered" and len(out.trace_id) == 32


async def test_the_money_on_the_wire_is_text_not_a_float(raw, fake):
    fake.script = [result("x", tokens_in=1000, tokens_out=500)]
    r = await raw.post("/v1/calls", json=BODY, headers=auth())
    assert r.status_code == 200 and r.json()["usd"] == "0.002000"


async def test_a_local_call_and_an_embedding_over_http(app_client):
    out = await app_client.call(req(alias="triage-local", output_schema=TRIAGE_SCHEMA))
    assert out.output == {"category": "bug"} and out.usd == 0
    emb = await app_client.embed(
        EmbedRequest(purpose="core.smoke", alias="embed", texts=["a", "b"])
    )
    assert emb.vectors[0] == [0.125, 0.0, -1.0]


async def test_prompts_are_registered_and_used_over_http(app_client, fake):
    h = await app_client.register_prompt("core.smoke", "You are a test.\n")
    assert h == prompt_digest("core.smoke", "You are a test.\n")
    fake.script = [result("x")]
    await app_client.call(req(system_prompt_hash=h))
    assert fake.requests[0].system == "You are a test.\n"


async def test_a_schema_failure_is_422_and_rebuilt_by_the_client(app_client, fake):
    fake.script = [result("nope"), result("nope")]
    with pytest.raises(gerr.SchemaValidationFailed) as e:
        await app_client.call(req(output_schema=TRIAGE_SCHEMA))
    assert e.value.attempts == 2 and e.value.errors == ["output is not valid JSON"]


ERRORS = [
    (gerr.BudgetExhausted("run", "r1", D("1.5"), D("0.2")), 402, "budget_exhausted"),
    (
        gerr.HardStopReached(datetime(2031, 3, 2, tzinfo=UTC), D("97"), D("97")),
        402,
        "hard_stop_reached",
    ),
    (gerr.NoCurrentCycle(), 402, "no_current_cycle"),
    (gerr.CostCeilingExceeded(D("1.2"), D("1")), 409, "cost_ceiling_exceeded"),
    (gerr.UpperTierNotAllowed("m", 100_001, 100_000), 409, "upper_tier_not_allowed"),
    (
        gerr.SchemaValidationFailed(2, ["/a: type constraint failed"]),
        422,
        "schema_validation_failed",
    ),
    (gerr.AliasUnknown("x"), 400, "alias_unknown"),
    (gerr.AliasDisabled("x"), 400, "alias_disabled"),
    (gerr.PromptNotFound("ab" * 32), 400, "prompt_not_found"),
    (gerr.PurposeUnknown("p.q"), 400, "purpose_unknown"),
    (gerr.RunIdRequired("autopilot.x"), 400, "run_id_required"),
    (gerr.ServerToolsNotAllowed(), 400, "server_tools_not_allowed"),
    (gerr.InvalidRequest("message_shape"), 400, "invalid_request"),
    (gerr.TokenCountFailed("m", "ProviderError"), 503, "token_count_failed"),
    (gerr.PriceTableIncomplete("m"), 503, "price_table_incomplete"),
    (gerr.LedgerBusy(), 503, "ledger_busy"),
    (gerr.LedgerUnavailable(), 503, "ledger_unavailable"),
    (gerr.ProviderError(retryable=True), 502, "provider_error"),
    (gerr.GatewayInternalError(), 500, "internal_error"),
]


@pytest.mark.parametrize(("error", "status", "code"), ERRORS, ids=[c for _, _, c in ERRORS])
async def test_every_typed_error_has_its_status_and_comes_back_as_its_type(error, status, code):
    async with http_for(Raising(error)) as http:
        r = await http.post("/v1/calls", json=BODY, headers=auth())
        assert (r.status_code, r.json()["error"]["code"]) == (status, code)
        client = GatewayClient("http://gateway.test", TOKEN, http=http)
        with pytest.raises(type(error)) as e:
            await client.call(req())
        assert vars(e.value).keys() == vars(error).keys()
        assert getattr(e.value, "retryable", None) == getattr(error, "retryable", None)
        for name, value in vars(error).items():
            if name != "__notes__":
                assert getattr(e.value, name) == value, name


async def test_an_unexpected_failure_is_an_opaque_500():
    async with http_for(Raising(RuntimeError("SECRET-internal"))) as http:
        r = await http.post("/v1/calls", json=BODY, headers=auth())
    assert r.status_code == 500 and "SECRET" not in r.text
    assert r.json() == {"error": {"code": "internal_error", "detail": {"retryable": False}}}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: {**b, "max_cost_usd": 0.5},
        lambda b: {**b, "max_tokens": "100"},
        lambda b: {**b, "tool_choice": {"type": "auto"}},
        lambda b: {**b, "extra_body": {"x": 1}},
        lambda b: {**b, "messages": []},
        lambda b: {k: v for k, v in b.items() if k != "purpose"},
    ],
    ids=["float-money", "string-int", "tool-choice", "extra-body", "no-messages", "no-purpose"],
)
async def test_a_bad_body_is_a_400_that_does_not_echo_the_input(raw, mutate):
    body = mutate({**BODY, "messages": [{"role": "user", "content": "SECRET-prompt"}]})
    r = await raw.post("/v1/calls", json=body, headers=auth())
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    assert "SECRET" not in r.text


async def test_provider_side_tools_in_the_body_are_a_typed_refusal(raw, fake):
    body = {**BODY, "tools": [{"type": "web_search_20250305", "name": "web_search"}]}
    r = await raw.post("/v1/calls", json=body, headers=auth())
    assert r.status_code == 400 and r.json()["error"]["code"] == "server_tools_not_allowed"
    assert fake.requests == []


async def test_a_body_over_the_limit_is_refused_unread(raw):
    big = json.dumps({**BODY, "messages": [{"role": "user", "content": "x" * MAX_BODY_BYTES}]})
    r = await raw.post("/v1/calls", content=big, headers=auth())
    assert r.status_code == 400 and r.json()["error"]["detail"]["reason"] == "body_too_large"


def refusal(r: httpx.Response) -> tuple[int, str, str]:
    return r.status_code, r.json()["error"]["code"], r.json()["error"]["detail"]["reason"]


async def test_an_oversized_schema_is_refused_with_its_own_reason(raw, fake):
    body = {**BODY, "output_schema": {"type": "object", "description": "x" * 70_000}}
    r = await raw.post("/v1/calls", json=body, headers=auth())
    assert refusal(r) == (400, "invalid_request", "schema_too_large")
    assert fake.requests == []


@pytest.mark.parametrize(
    ("field", "count", "reason"),
    [("messages", 2_001, "too_many_messages"), ("tools", 257, "too_many_tools")],
)
async def test_a_list_over_its_cap_is_refused_with_its_own_reason(raw, fake, field, count, reason):
    body = {**BODY, field: [{"role": "user", "content": "x"}] * count}
    r = await raw.post("/v1/calls", json=body, headers=auth())
    assert refusal(r) == (400, "invalid_request", reason)
    assert fake.requests == []


async def test_a_body_with_many_unknown_fields_is_one_refusal(raw, fake):
    body = {**BODY, **{f"x{i}": 1 for i in range(100_000)}}
    r = await raw.post("/v1/calls", json=body, headers=auth())
    assert refusal(r) == (400, "invalid_request", "body") and fake.requests == []


@pytest.mark.parametrize(
    ("amount", "reason"),
    [
        ("0.0000001", "invalid_amount"),
        ("100000000", "invalid_amount"),
        ("0." + "1" * 61, "invalid_amount"),
        ("1E-999", "invalid_amount"),
        ("1e999", "body"),
        ("NaN", "body"),
        ("Infinity", "body"),
        ("-1", "body"),
    ],
)
async def test_a_max_cost_that_cannot_be_held_exactly_is_a_400(raw, fake, amount, reason):
    r = await raw.post("/v1/calls", json={**BODY, "max_cost_usd": amount}, headers=auth())
    assert refusal(r) == (400, "invalid_request", reason)
    assert fake.requests == []


async def test_tokens_are_kept_only_as_digests(gw):
    for bad in (TOKEN, digest(TOKEN).upper(), digest(TOKEN)[:-1]):
        with pytest.raises(gerr.GatewayConfigError):
            create_app(gw, {"svc": bad}, {"svc": POLICY})


async def test_the_client_reports_an_unreachable_gateway_as_a_retryable_typed_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(gerr.GatewayUnavailable) as e:
        await GatewayClient("http://gateway.test", TOKEN, http=http).call(req())
    assert e.value.retryable is True


@pytest.mark.parametrize(
    "response",
    [httpx.Response(200, text="<html>"), httpx.Response(502, text="bad gateway"),
     httpx.Response(200, json={"unexpected": 1}), httpx.Response(402, json={"error": "x"})],
)  # fmt: skip
async def test_the_client_never_returns_or_raises_a_raw_http_failure(response):
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: response))
    with pytest.raises(gerr.GatewayUnavailable):
        await GatewayClient("http://gateway.test", TOKEN, http=http).call(req())


async def test_an_unknown_error_code_still_becomes_a_typed_gateway_error():
    body = {"error": {"code": "something_new", "detail": {"retryable": True}}}
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(418, json=body))
    )
    with pytest.raises(gerr.GatewayError) as e:
        await GatewayClient("http://gateway.test", TOKEN, http=http).call(req())
    assert e.value.code == "something_new" and e.value.retryable is True


async def test_a_reply_with_a_lone_surrogate_is_still_a_rendered_200(raw, fake):
    fake.script = [result("ok \ud800 done")]
    r = await raw.post("/v1/calls", json=BODY, headers=auth())
    assert r.status_code == 200 and "ok" in r.json()["text"]


async def test_an_output_that_parses_to_infinity_is_a_schema_failure_not_a_server_error(raw, fake):
    fake.script = [result('{"a": 1e999}')] * 2
    body = {**BODY, "output_schema": {"type": "object"}}
    r = await raw.post("/v1/calls", json=body, headers=auth())
    assert r.status_code == 422 and r.json()["error"]["code"] == "schema_validation_failed"


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize(
    "where",
    ['{"const": %s}', '{"enum": [1, %s]}', '{"minimum": %s}', '{"multipleOf": %s}',
     '{"properties": {"a": {"const": [{"x": %s}]}}}'],
    ids=["const", "enum", "minimum", "multipleOf", "nested"],
)  # fmt: skip
async def test_a_schema_holding_a_non_finite_number_is_refused_at_the_door(
    raw, fake, literal, where
):
    body = json.dumps({**BODY, "output_schema": "SCHEMA"}).replace('"SCHEMA"', where % literal)
    r = await raw.post(
        "/v1/calls", content=body, headers={**auth(), "content-type": "application/json"}
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    # "body" comes only from the request model; the validator built later would say
    # "schema_number_not_finite"
    assert r.json()["error"]["detail"]["reason"] == "body"
    assert fake.requests == []


def test_the_process_freezes_what_it_holds_once_however_often_a_service_starts():
    """Objects alive when the service first starts (modules, configuration, the wiring) live
    as long as the process: they are moved out of the collector's generations once, so a full
    collection during a request does not walk them. A later start in the same process (a
    second application, or the same one started again) freezes nothing more: what it would
    freeze then includes whatever earlier work left alive, which would never be collected."""
    import subprocess
    import sys

    code = (
        "import asyncio, gc\n"
        "calls = []\n"
        "gc.freeze = lambda: calls.append(1)\n"
        "from tars.gateway.app import create_app\n"
        "async def main():\n"
        "    first, second = create_app(object(), {}, {}), create_app(object(), {}, {})\n"
        "    assert calls == [], calls  # building an application is not starting it\n"
        "    for app in (first, second, first):\n"
        "        async with app.router.lifespan_context(app):\n"
        "            assert calls == [1], calls\n"
        "asyncio.run(main())\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, check=False)
    assert done.returncode == 0, done.stderr.decode()[-2000:]


def test_importing_the_gateway_freezes_nothing():
    import subprocess
    import sys

    code = (
        "import gc\n"
        "calls = []\n"
        "gc.freeze = lambda: calls.append(1)\n"
        "import tars.gateway.app, tars.gateway.service, tars.gateway.schema_check\n"
        "raise SystemExit(len(calls))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
