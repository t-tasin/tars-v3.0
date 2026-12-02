"""What the gateway refuses before it spends anything, and what it will and will not send."""

import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tars.gateway.config import AliasTable
from tars.gateway.errors import (
    GatewayConfigError,
    InvalidRequest,
    PurposeUnknown,
    ServerToolsNotAllowed,
)
from tars.gateway.providers.base import ProviderRequest, input_byte_bound
from tests.gateway.conftest import LOCAL_URL
from tests.gateway.helpers import (
    TRIAGE_SCHEMA,
    all_calls,
    req,
    reservations,
    result,
    target,
    user,
)


def table(*targets) -> AliasTable:
    return AliasTable("t", {t.alias: t for t in targets})


async def test_unknown_purpose_is_refused_for_paid_and_local_calls(gw, fake, local_server, gw_db):
    for alias in ("fix-cheap", "triage-local"):
        with pytest.raises(PurposeUnknown) as e:
            await gw.call(req(purpose="nonsense.thing", alias=alias))
        assert e.value.purpose == "nonsense.thing"
    assert fake.requests == [] and local_server.requests == []
    assert await reservations(gw_db) == [] and await all_calls(gw_db) == []


async def test_purpose_is_never_rewritten(gw, fake, gw_db):
    fake.script = [result("x")]
    await gw.call(req(purpose="core.smoke.deep.name"))
    (row,) = await all_calls(gw_db)
    assert row.purpose == "core.smoke.deep.name" and row.budget_line == "experiments"


async def test_server_tools_are_refused_with_a_typed_error(gw, fake, gw_db):
    tools = [{"type": "web_search_20250305", "name": "web_search"}]
    with pytest.raises(ServerToolsNotAllowed):
        await gw.call(req(tools=tools))
    assert fake.requests == [] and await reservations(gw_db) == []


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "user", "content": "hi", "tools": [{"name": "x"}]},
        {"role": "system", "content": "hi"},
        {"role": "user"},
        {"role": "user", "content": "\ud800"},
    ],
    ids=["blocks", "extra-key", "system-role", "no-content", "lone-surrogate"],
)
async def test_messages_are_plain_text_from_user_or_assistant(gw, fake, message):
    with pytest.raises(InvalidRequest):
        await gw.call(req(messages=[message]))
    assert fake.requests == []


class CountingDict(dict):
    """A dict that counts how often its keys are iterated."""

    iterations = 0

    def __iter__(self):
        CountingDict.iterations += 1
        return super().__iter__()


def test_a_message_with_extra_keys_is_refused_without_reading_them():
    from tars.gateway.service import Gateway

    message = CountingDict({"role": "user", "content": "hi", **{f"k{i}": 0 for i in range(10)}})
    CountingDict.iterations = 0
    with pytest.raises(InvalidRequest) as e:
        Gateway._check_messages([message])
    assert e.value.reason == "message_shape" and CountingDict.iterations == 0
    assert Gateway._check_messages([CountingDict(role="user", content="hi")]) == [user("hi")]


@pytest.mark.parametrize("extra", ["tool_choice", "extra_body", "extra_headers", "base_url"])
def test_unknown_request_fields_are_refused(extra):
    with pytest.raises(ValidationError):
        req(**{extra: "x"})


@pytest.mark.parametrize("bad", [0.5, True, "NaN", "-1"])
def test_max_cost_must_be_an_exact_non_negative_decimal(bad):
    with pytest.raises(ValidationError):
        req(max_cost_usd=bad)


# The ledger keeps money as NUMERIC(14,6): eight digits before the point and six after.
@pytest.mark.parametrize(
    "bad",
    [
        "0.0000001",
        "0.5000000",
        "100000000",
        "0." + "1" * 61,
        "1" * 61,
        "1E-999",
        "1E+8",
        "0E-1000",
    ],
    ids=[
        "seven-places",
        "trailing-zero-places",
        "nine-digits",
        "sixty-one-places",
        "sixty-one-digits",
        "small-exponent",
        "large-exponent",
        "zero-with-exponent",
    ],
)
def test_a_max_cost_the_ledger_cannot_hold_exactly_is_refused(bad):
    with pytest.raises(InvalidRequest) as e:
        req(max_cost_usd=bad)
    assert e.value.reason == "invalid_amount"


@pytest.mark.parametrize("good", ["99999999.999999", "0.000001", "0", "1E+2", "5E-1"])
def test_a_max_cost_within_the_ledgers_digits_is_read(good):
    assert req(max_cost_usd=good).max_cost_usd == Decimal(good)


async def test_the_largest_max_cost_is_carried_through_a_retry(gw, fake):
    """The ceiling of a retry is the maximum less what the first attempt cost, worked out
    exactly; with the ledger's largest amount that cannot round."""
    fake.script = [result("not json"), result('{"category":"bug"}')]
    out = await gw.call(req(output_schema=TRIAGE_SCHEMA, max_cost_usd="99999999.999999"))
    assert out.output == {"category": "bug"} and len(fake.requests) == 2


async def test_batch_is_refused_because_no_provider_here_prices_it(gw, fake):
    with pytest.raises(InvalidRequest) as e:
        await gw.call(req(batch=True))
    assert e.value.reason == "batch_not_supported" and fake.requests == []


async def test_an_invalid_output_schema_is_refused_before_any_call(gw, fake):
    with pytest.raises(InvalidRequest):
        await gw.call(req(output_schema={"type": "no-such-type"}))
    assert fake.requests == []


async def test_register_prompt_needs_a_known_purpose(gw):
    with pytest.raises(PurposeUnknown):
        await gw.register_prompt("nonsense.thing", "text")
    with pytest.raises(InvalidRequest):
        await gw.register_prompt("core.smoke", "a\x00b")


# ---- alias parameters


async def test_alias_params_reach_the_provider_as_plain_json_data(build_gateway, fake):
    t = target(
        "tuned", "fake", "fake-flat", paid=False,
        params={"temperature": 0.2, "top_k": 40, "stop": ["END", "STOP"]},
    )  # fmt: skip
    fake.script = [result("x")]
    gw = build_gateway(aliases=table(t), providers={"fake": fake})
    await gw.call(req(alias="tuned"))
    params = fake.requests[0].params
    assert params == {"temperature": 0.2, "top_k": 40, "stop": ["END", "STOP"]}
    assert type(params) is dict and type(params["stop"]) is list
    assert json.loads(json.dumps(params)) == params


@pytest.mark.parametrize(
    "param",
    ["base_url", "extra_headers", "extra_body", "tools", "tool_choice", "mcp_servers", "model"],
)
def test_params_off_the_allow_list_are_refused_at_construction(build_gateway, fake, param):
    t = target("bad", "fake", "fake-flat", paid=False, params={param: "x"})
    with pytest.raises(GatewayConfigError):
        build_gateway(aliases=table(t), providers={"fake": fake})


@pytest.mark.parametrize("value", [True, "hot", float("nan"), [1]])
def test_params_with_the_wrong_kind_of_value_are_refused(build_gateway, fake, value):
    t = target("bad", "fake", "fake-flat", paid=False, params={"temperature": value})
    with pytest.raises(GatewayConfigError):
        build_gateway(aliases=table(t), providers={"fake": fake})


def test_a_disabled_alias_with_bad_params_is_refused_too(build_gateway, fake):
    t = target("bad", "fake", "fake-flat", paid=False, enabled=False, params={"extra_body": {}})
    with pytest.raises(GatewayConfigError):
        build_gateway(aliases=table(t), providers={"fake": fake})


def test_a_local_alias_with_a_public_address_is_refused(build_gateway, local_server):
    from tars.gateway.providers.llamacpp import LlamaCppProvider

    t = target("far", "llamacpp", "m", paid=False, base_url="http://8.8.8.8:8080")
    with pytest.raises(GatewayConfigError):
        build_gateway(
            aliases=table(t),
            providers={
                "llamacpp@http://8.8.8.8:8080": LlamaCppProvider(LOCAL_URL, local_server.client())
            },
        )


def test_an_enabled_alias_needs_its_provider(build_gateway, fake):
    t = target("lost", "llamacpp", "m", paid=False, base_url=LOCAL_URL)
    with pytest.raises(GatewayConfigError):
        build_gateway(aliases=table(t), providers={"fake": fake})


def test_a_paid_provider_cannot_be_configured_as_free(build_gateway, fake):
    t = target("sneaky", "anthropic", "claude-x", paid=False)
    with pytest.raises(GatewayConfigError):
        build_gateway(aliases=table(t), providers={"anthropic": fake})


# ---- the byte bound


def preq(**over):
    fields = {
        "model": "m", "system": None, "messages": [user("hi")], "output_schema": None,
        "max_tokens": 10, "cache_policy": "none", "params": {},
    }  # fmt: skip
    return ProviderRequest(**{**fields, **over})


def test_the_bound_grows_with_every_part_of_the_request():
    base = input_byte_bound(preq())
    assert input_byte_bound(preq(system="s" * 1000)) >= base + 1000
    assert input_byte_bound(preq(messages=[user("hi"), user("m" * 1000)])) >= base + 1000
    assert input_byte_bound(preq(output_schema={"description": "d" * 1000})) >= base + 1000
    assert input_byte_bound(preq(params={"stop": ["x" * 1000]})) >= base + 1000
    assert input_byte_bound(preq(model="n" * 1000)) >= base + 999


def test_the_bound_is_never_below_the_utf8_length_of_the_text_sent():
    text = "é€😀" * 500 + '"\\\n\t'
    system = "ünï" * 100
    schema = {"description": "日本語" * 100}
    sent = (
        len(text.encode())
        + len(system.encode())
        + len(json.dumps(schema, ensure_ascii=False).encode())
    )
    bound = input_byte_bound(preq(system=system, messages=[user(text)], output_schema=schema))
    assert bound >= sent + 4096  # plus the framing allowance


def test_framing_is_counted_per_message():
    one = input_byte_bound(preq(messages=[user("a")]))
    two = input_byte_bound(preq(messages=[user("a"), user("")]))
    assert two - one >= 256
