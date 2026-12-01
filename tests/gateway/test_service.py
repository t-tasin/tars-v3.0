"""The gateway's call path: pricing, reservation, settlement, recording, structured output."""

from decimal import Decimal

import pytest

from tars.core.events_query import events_after
from tars.gateway.errors import (
    AliasDisabled,
    AliasUnknown,
    BudgetExhausted,
    CostCeilingExceeded,
    PriceTableIncomplete,
    PromptNotFound,
    ProviderError,
    PurposeUnknown,
    SchemaValidationFailed,
    TokenCountFailed,
    UpperTierNotAllowed,
)
from tars.ledger.spend import cycle_spend
from tests.gateway.helpers import (
    RUN,
    TRIAGE_SCHEMA,
    all_calls,
    calls_for,
    llm_call,
    open_reservations,
    req,
    reservation_for,
    reservations,
    result,
    user,
)
from tests.ledger.helpers import FIRST_START

D = Decimal


async def test_local_call_records_zero_dollars_tokens_and_speed(gw, gw_db, local_server):  # COST-03
    r = await gw.call(req(alias="triage-local", output_schema=TRIAGE_SCHEMA))
    row = await llm_call(gw_db, r.call_id)
    assert row.usd == 0 and row.tokens_out > 0 and row.tokens_per_second > 0
    assert row.latency_ms >= 0 and row.price_version == "local" and row.reservation_id is None
    assert r.output == {"category": "bug"} and r.usd == 0
    assert await reservations(gw_db) == []
    sent = local_server.requests[0]
    assert sent.url.path == "/v1/chat/completions"


async def test_row_has_every_cost01_field(gw, gw_db, fake):  # COST-01
    h = await gw.register_prompt("core.smoke", "You are a test.\n")
    fake.script = [result("fine", cache_read_tokens=7)]
    r = await gw.call(req(alias="fix-cheap", system_prompt_hash=h))
    row = await llm_call(gw_db, r.call_id)
    for f in [
        "run_id", "purpose", "provider", "model", "tokens_in", "tokens_out", "cache_write",
        "cache_read", "batch", "usd", "price_version", "latency_ms", "prompt_hash", "trace_id",
        "status",
    ]:  # fmt: skip
        assert getattr(row, f) is not None, f
    assert (row.tokens_in, row.tokens_out, row.cache_read) == (100, 50, 7)
    assert (row.provider, row.model, row.alias, row.status) == (
        "fake", "fake-tiered", "fix-cheap", "ok",
    )  # fmt: skip
    assert row.price_version == "fake-2031-01-01" and row.budget_line == "experiments"
    assert row.usd == D("0.0002007").quantize(D("0.000001"), rounding="ROUND_CEILING")
    assert row.trace_id == r.trace_id and r.text == "fine" and r.output is None


async def test_paid_call_reserves_before_the_provider_and_settles_the_exact_cost(
    gw, gw_db, fake
):  # COST-05
    seen = []

    original = fake.complete

    async def spy(preq):
        seen.append(await open_reservations(gw_db))  # what exists while the provider runs
        return await original(preq)

    fake.complete = spy
    fake.script = [result("x", tokens_in=1000, tokens_out=500)]
    r = await gw.call(req(alias="fix-cheap"))
    assert len(seen) == 1 and len(seen[0]) == 1 and seen[0][0][1] == "open"
    _, state, reserved, settled = await reservation_for(gw_db, r.call_id)
    assert state == "settled" and settled == D("0.002") and reserved > settled
    assert await open_reservations(gw_db) == []


async def test_a_cached_prefix_is_reserved_at_the_dearest_input_rate(gw, fake, gw_db):
    fake.script = [result("x"), result("x")]
    plain = await gw.call(req(alias="fix-strong"))
    cached = await gw.call(req(alias="fix-strong", cache_policy="stable_prefix"))
    # fake-flat: input 1.00 but cache writes cost 1.25 and 2.00 per million tokens
    assert (await reservation_for(gw_db, cached.call_id))[2] > (
        await reservation_for(gw_db, plain.call_id)
    )[2]


async def test_unpaid_fake_reserves_nothing_but_is_recorded(gw, gw_db, fake):
    fake.script = [result("x")]
    r = await gw.call(req(alias="free-fake"))
    row = await llm_call(gw_db, r.call_id)
    assert row.usd == 0 and row.reservation_id is None and row.price_version == "local"
    assert (
        await reservations(gw_db) == []
        and (await cycle_spend(gw_db, FIRST_START)).effective_usd == 0
    )


async def test_invalid_output_twice_gives_typed_error_never_text(gw, gw_db, fake):  # CORE-08
    fake.script = [result('{"bad":1}'), result("not json")]
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(output_schema=TRIAGE_SCHEMA))
    assert e.value.attempts == 2 and len(fake.requests) == 2
    assert e.value.errors == ["output is not valid JSON"]
    rows = await all_calls(gw_db)
    assert [r.status for r in rows] == ["schema_invalid", "schema_failed"]
    # each attempt was reserved and settled on its own
    assert [r[1] for r in await reservations(gw_db)] == ["settled", "settled"]
    assert len({r.reservation_id for r in rows}) == 2


async def test_invalid_then_valid_returns_object(gw, gw_db, fake):  # CORE-08
    fake.script = [result('{"category":"other"}'), result('{"category":"feature"}')]
    r = await gw.call(req(output_schema=TRIAGE_SCHEMA, alias="fix-cheap"))
    assert r.output == {"category": "feature"} and r.text is None
    first, second = fake.requests
    assert second.messages[:-1] == first.messages
    retry = second.messages[-1]
    assert retry["role"] == "user" and "/category: enum constraint failed" in retry["content"]
    assert "other" not in retry["content"]  # the model's own value is not echoed back
    rows = await all_calls(gw_db)
    assert [x.status for x in rows] == ["schema_invalid", "ok"] and r.call_id == rows[1].id
    assert [x[1] for x in await reservations(gw_db)] == ["settled", "settled"]
    assert r.usd == rows[1].usd


async def test_schema_error_lines_never_carry_the_models_values(gw, fake):
    secret = "SECRET-MODEL-VALUE"
    fake.script = [result(f'{{"category":"{secret}"}}')] * 2
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(output_schema=TRIAGE_SCHEMA))
    assert (
        secret not in repr(e.value.errors)
        and secret not in fake.requests[1].messages[-1]["content"]
    )


async def test_retry_that_does_not_fit_the_ceiling_reports_the_schema_failure(gw, gw_db, fake):
    fake.script = [result("not json", tokens_in=1000, tokens_out=1000)]
    # the first attempt's worst case (about 0.0066) fits; after it cost 0.003 the 0.005 left
    # does not fit a second attempt's worst case (about 0.0069), so the retry is not made
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(output_schema=TRIAGE_SCHEMA, max_cost_usd=D("0.008"), max_tokens=1000))
    assert e.value.attempts == 1 and len(fake.requests) == 1
    assert [r.status for r in await all_calls(gw_db)] == ["schema_invalid"]


async def test_local_output_is_validated_on_our_side_too(gw, local_server):
    local_server.content = '{"category":"unknown-kind"}'
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(alias="triage-local", output_schema=TRIAGE_SCHEMA))
    assert e.value.attempts == 2 and len(local_server.requests) == 2


async def test_exhausted_budget_makes_no_provider_call(gw, ledger, fake, gw_db):  # COST-05
    await ledger.reserve(purpose="core.smoke", run_id=None, amount_usd=D("15"))
    with pytest.raises(BudgetExhausted):
        await gw.call(req(purpose="core.smoke", alias="fix-cheap"))
    assert fake.requests == [] and await all_calls(gw_db) == []


async def test_incomplete_price_refuses_paid_alias(gw, fake, gw_db):
    with pytest.raises(PriceTableIncomplete) as e:
        await gw.call(req(alias="null-priced"))
    assert e.value.model == "fake-null" and fake.requests == []
    assert await reservations(gw_db) == []


async def test_disabled_alias_refused(gw, local_server):
    with pytest.raises(AliasDisabled):
        await gw.call(req(alias="rerank"))
    assert local_server.requests == []


async def test_unknown_alias_refused(gw):
    with pytest.raises(AliasUnknown):
        await gw.call(req(alias="nope"))


async def test_worst_case_above_max_cost_is_refused_before_reserving(gw, fake, gw_db):
    with pytest.raises(CostCeilingExceeded) as e:
        await gw.call(req(alias="fix-cheap", max_tokens=100_000, max_cost_usd=D("0.01")))
    assert e.value.worst_case_usd > e.value.max_cost_usd == D("0.01")
    assert fake.requests == [] and await reservations(gw_db) == []


# fix-cheap is priced as fake-tiered: threshold 100,000 tokens, base input 1.00 and upper input
# 5.00 per million tokens
async def test_byte_bound_at_or_under_threshold_is_base_tier_without_counting(gw, fake, gw_db):
    fake.script = [result("x")]
    r = await gw.call(req(alias="fix-cheap", messages=[user("x" * 50_000)]))
    assert fake.count_calls == 0 and (await llm_call(gw_db, r.call_id)).price_tier == "base"


async def test_large_bytes_but_small_token_count_is_base_tier(gw, fake, gw_db):
    fake.token_count = 30_000
    fake.script = [result("x")]
    r = await gw.call(
        req(alias="fix-cheap", messages=[user("x" * 120_000)], max_tokens=1, max_cost_usd=D("1"))
    )
    assert fake.count_calls == 1
    assert (await reservation_for(gw_db, r.call_id))[2] == D(
        "0.030002"
    )  # 30,000 tokens at 1.00 plus one output token
    assert (await llm_call(gw_db, r.call_id)).price_tier == "base"


async def test_count_exactly_at_threshold_is_still_base_tier(gw, fake, gw_db):
    fake.token_count = 100_000
    fake.script = [result("x")]
    r = await gw.call(
        req(alias="fix-cheap", messages=[user("x" * 100_001)], max_tokens=1, max_cost_usd=D("1"))
    )
    assert (await reservation_for(gw_db, r.call_id))[2] == D("0.100002")


async def test_request_over_tier_threshold_is_refused_by_default(gw, fake, gw_db):
    fake.token_count = 100_001
    with pytest.raises(UpperTierNotAllowed) as e:
        await gw.call(req(alias="fix-cheap", messages=[user("x" * 100_001)]))
    assert e.value.threshold_tokens == 100_000 and e.value.prompt_tokens == 100_001
    assert fake.requests == [] and await open_reservations(gw_db) == []


async def test_request_over_tier_threshold_allowed_when_flag_set_and_reserved_at_upper_prices(
    gw, fake, gw_db
):
    fake.token_count = 100_001
    fake.script = [result("x", tokens_in=100_001, tokens_out=0)]
    r = await gw.call(
        req(
            alias="fix-cheap",
            messages=[user("x" * 100_001)],
            allow_upper_tier=True,
            max_tokens=1,
            max_cost_usd=D("1"),
        )
    )
    reserved = (await reservation_for(gw_db, r.call_id))[2]
    assert reserved >= D("0.500005")  # the upper input rate on at least the byte count
    row = await llm_call(gw_db, r.call_id)
    assert row.price_tier == "upper" and row.usd == D("0.500005")


async def test_token_count_failure_refuses_with_typed_error(gw, fake, gw_db):
    fake.token_count = ProviderError(retryable=True)
    with pytest.raises(TokenCountFailed) as e:
        await gw.call(req(alias="fix-cheap", messages=[user("x" * 100_001)]))
    assert e.value.reason == "ProviderError" and e.value.retryable
    assert fake.requests == [] and await open_reservations(gw_db) == []


@pytest.mark.parametrize("bad", [-1, True, "30000", 3.5])
async def test_a_nonsense_token_count_refuses_the_request(gw, fake, gw_db, bad):
    fake.token_count = bad
    with pytest.raises(TokenCountFailed):
        await gw.call(req(alias="fix-cheap", messages=[user("x" * 100_001)]))
    assert fake.requests == [] and await reservations(gw_db) == []


async def test_request_bound_counts_the_system_prompt_and_the_schema(gw, fake):
    """Neither is in `messages`, and both are sent: each alone can push a request over."""
    fake.token_count = 10
    fake.script = [result('{"category":"bug"}')] * 3
    h = await gw.register_prompt("core.smoke", "s" * 120_000)
    await gw.call(req(alias="fix-cheap", system_prompt_hash=h))
    assert fake.count_calls == 1
    # a schema may be at most 64 KiB, so it takes a message to carry the request over
    big_schema = {**TRIAGE_SCHEMA, "description": "d" * 60_000}
    small = [user("x" * 45_000)]
    await gw.call(req(alias="fix-cheap", messages=small))
    assert fake.count_calls == 1  # the message alone is under the threshold
    await gw.call(req(alias="fix-cheap", messages=small, output_schema=big_schema))
    assert fake.count_calls == 2


async def test_prompt_hash_resolves_to_exact_text(gw, gw_db, fake):  # CORE-12
    fake.script = [result("x")]
    h = await gw.register_prompt("core.smoke", "You are a test.\n")
    assert await gw.register_prompt("core.smoke", "You are a test.\n") == h
    row = await llm_call(gw_db, (await gw.call(req(system_prompt_hash=h))).call_id)
    assert row.prompt_hash == h and fake.requests[0].system == "You are a test.\n"
    from sqlalchemy import text

    async with gw_db.session() as s:
        stored = await s.execute(text("SELECT text FROM prompt_versions WHERE hash=:h"), {"h": h})
        assert stored.scalar_one() == "You are a test.\n"


async def test_unknown_prompt_hash_is_refused(gw, fake):
    with pytest.raises(PromptNotFound):
        await gw.call(req(system_prompt_hash="0" * 64))
    assert fake.requests == []


async def test_escalation_recorded_with_both_attempts(gw, gw_db, fake):  # CORE-11
    fake.script = [result("a"), result("b")]
    a = await gw.call(req(alias="fix-cheap", run_id=RUN))
    await gw.call(req(alias="fix-strong", run_id=RUN, escalated_from=a.call_id))
    rows = await calls_for(gw_db, RUN)
    assert [r.escalated_from for r in rows] == [None, str(a.call_id)]
    assert [r.model for r in rows] == ["fake-tiered", "fake-flat"]


async def test_model_span_emitted_with_usage(gw, in_memory_exporter, fake, gw_db):  # OBS-01
    fake.script = [result("PRIVATE-COMPLETION", tokens_in=1000, tokens_out=500)]
    r = await gw.call(req(alias="fix-cheap", messages=[user("PRIVATE-PROMPT")]))
    spans = {s.name: s for s in in_memory_exporter.get_finished_spans()}
    model_span = spans["chat fake-tiered"]
    assert model_span.attributes["gen_ai.usage.input_tokens"] == 1000
    assert model_span.attributes["gen_ai.usage.output_tokens"] == 500
    assert D(model_span.attributes["tars.cost_usd"]) == D("0.002")
    assert model_span.attributes["tars.purpose"] == "core.smoke"
    assert model_span.parent.span_id == spans["gateway call"].context.span_id
    assert format(model_span.context.trace_id, "032x") == r.trace_id
    assert "PRIVATE" not in repr([dict(s.attributes) for s in spans.values()])


async def test_each_attempt_gets_its_own_model_span_in_one_trace(
    gw, in_memory_exporter, fake, gw_db
):
    fake.script = [result("no"), result('{"category":"bug"}')]
    r = await gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA))
    spans = [s for s in in_memory_exporter.get_finished_spans() if s.name.startswith("chat")]
    assert len(spans) == 2 and {format(s.context.trace_id, "032x") for s in spans} == {r.trace_id}
    assert {(await llm_call(gw_db, c.id)).trace_id for c in await all_calls(gw_db)} == {r.trace_id}


async def test_recorded_call_is_announced_with_identifiers_and_amounts_only(gw, gw_db, fake, db_as):
    fake.script = [result("PRIVATE-COMPLETION")]
    r = await gw.call(req(alias="fix-cheap", messages=[user("PRIVATE-PROMPT")]))
    events = [
        e for _, e in await events_after(db_as("tars_readapi"), 0) if e.type == "llm.call_recorded"
    ]
    assert len(events) == 1
    e = events[0]
    assert e.source == "gateway" and e.run_id == RUN and e.trace_id == r.trace_id
    assert e.payload["call_id"] == str(r.call_id) and D(e.payload["usd"]) == D("0.0002")
    assert set(e.payload) == {
        "call_id", "purpose", "alias", "provider", "model", "status", "tokens_in", "tokens_out",
        "usd", "price_tier", "reservation_id", "service",
    }  # fmt: skip
    assert "PRIVATE" not in repr(e.payload)


async def test_embed_records_the_call_and_returns_vectors(gw, gw_db):
    from tars.gateway.schemas import EmbedRequest

    out = await gw.embed(EmbedRequest(purpose="core.smoke", alias="embed", texts=["a", "b"]))
    assert out.vectors == [[0.125, 0.0, -1.0], [0.5, -0.25, 1.0]]
    row = await llm_call(gw_db, out.call_id)
    assert row.tokens_in == 9 and row.usd == 0 and row.status == "ok"
    assert await reservations(gw_db) == []


async def test_paid_embedding_aliases_are_refused(gw):
    from tars.gateway.errors import InvalidRequest
    from tars.gateway.schemas import EmbedRequest

    with pytest.raises(InvalidRequest):
        await gw.embed(EmbedRequest(purpose="core.smoke", alias="fix-cheap", texts=["a"]))


def first_attempt_content(n: int) -> list[dict[str, str]]:
    return [user("x" * n)]


def largest_message_within_threshold() -> int:
    """The longest single message whose request stays within the 100,000-unit threshold."""
    from tars.gateway.providers.base import ProviderRequest, input_byte_bound

    def bound(n: int) -> int:
        preq = ProviderRequest(
            "fake-tiered", None, first_attempt_content(n), TRIAGE_SCHEMA, 100, "none", {}
        )
        return input_byte_bound(preq)

    n = 80_000
    while bound(n + 1) <= 100_000:
        n += 1
    return n


@pytest.mark.parametrize(
    "refusal",
    [ProviderError(retryable=True), RuntimeError("SECRET"), 100_001],
    ids=["count-failure", "count-crash", "upper-tier"],
)
async def test_a_retry_that_is_refused_is_reported_as_the_schema_failure_with_the_cause(
    gw, fake, gw_db, refusal
):
    """The retry grows the request past the tier threshold. Whatever refuses it, the caller
    sees the schema failure its first attempt implied, with the refusal as its cause."""
    fake.script = [result("not json")]
    fake.token_count = refusal
    messages = first_attempt_content(largest_message_within_threshold())
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(alias="fix-cheap", messages=messages, output_schema=TRIAGE_SCHEMA))
    assert e.value.attempts == 1 and len(fake.requests) == 1 and fake.count_calls == 1
    expected = UpperTierNotAllowed if refusal == 100_001 else TokenCountFailed
    assert isinstance(e.value.__cause__, expected)
    assert [r[1] for r in await reservations(gw_db)] == ["settled"]


async def test_a_retry_refused_for_budget_is_the_schema_failure_with_the_cause(
    build_gateway, ledger, fake, gw_db
):
    class SecondRefused:
        def __init__(self, inner):
            self.inner, self.calls = inner, 0
            self.budget = inner.budget

        async def reserve(self, **kw):
            self.calls += 1
            if self.calls == 2:
                raise BudgetExhausted("line", "experiments", D("1"), D("0"))
            return await self.inner.reserve(**kw)

        async def settle(self, *a):
            return await self.inner.settle(*a)

        async def release(self, *a):
            return await self.inner.release(*a)

    fake.script = [result("not json")]
    gw = build_gateway(ledger=SecondRefused(ledger))
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA))
    assert e.value.attempts == 1 and isinstance(e.value.__cause__, BudgetExhausted)


async def test_a_provider_failure_on_the_retry_is_still_the_provider_error(gw, fake):
    fake.script = [result("not json"), ProviderError(retryable=True)]
    with pytest.raises(ProviderError):
        await gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA))


@pytest.mark.parametrize(
    ("failure", "retryable"),
    [
        (ProviderError(retryable=True), True),
        (ProviderError(retryable=False), False),
        (RuntimeError("x"), False),
    ],
)
async def test_token_count_failure_is_retryable_only_if_the_cause_was(gw, fake, failure, retryable):
    fake.token_count = failure
    with pytest.raises(TokenCountFailed) as e:
        await gw.call(req(alias="fix-cheap", messages=[user("x" * 100_001)]))
    assert e.value.retryable is retryable


async def test_the_span_names_a_purpose_only_after_it_was_validated(gw, in_memory_exporter):
    with pytest.raises(PurposeUnknown):
        await gw.call(req(purpose="SECRET-nonsense.x"))
    assert "SECRET" not in repr(
        [dict(s.attributes) for s in in_memory_exporter.get_finished_spans()]
    )
