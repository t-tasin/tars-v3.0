"""The money arithmetic is exact whatever the caller's decimal context, validates its
counts, and never returns a base-tier bound that a request could exceed."""

import decimal
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tars.gateway.config import (
    InvalidUsage,
    TierBoundError,
    Usage,
    load_price_table,
    round_up_micro,
)

REPO = Path(__file__).resolve().parents[2]
FAKE = REPO / "tests/fixtures/prices_fake.yaml"
REAL = REPO / "config/prices/anthropic.yaml"


@pytest.fixture(scope="module")
def t():
    return load_price_table(FAKE)


@pytest.fixture(scope="module")
def real():
    return load_price_table(REAL)


@pytest.fixture
def hostile_context():
    ctx = decimal.Context(prec=4, rounding=ROUND_DOWN, traps=[])
    with decimal.localcontext(ctx):
        yield


def test_cost_is_exact_under_a_hostile_caller_context(real, hostile_context):
    # exact value 0.123462; a 4-digit round-down context would give 0.1234
    cost, tier = real.cost("claude-sonnet-5-5", Usage(123_462, 0), batch=True)
    assert (cost, tier) == (Decimal("0.123462"), "base")


def test_cost_with_many_digits_is_exact_under_a_hostile_caller_context(t, hostile_context):
    u = Usage(123_457, 7_891, 1_111, 2_222, 33_333)
    # by hand, in cents per million: 12,345,700 + 1,578,200 + 138,875 + 444,400 + 333,330
    expected = Decimal("0.14840505")  # = 14,840,505 / 10**8
    assert t.cost("fake-flat", u, batch=False)[0] == expected


def test_worst_case_is_exact_under_a_hostile_caller_context(t, hostile_context):
    got = t.worst_case("fake-flat", 123_457, 7_891, batch=False, input_rate="input", tier="base")
    assert got == Decimal("0.139239")  # (12,345,700 + 1,578,200) / 10**8


def test_the_callers_context_is_left_untouched(t):
    before = decimal.getcontext().copy()
    t.cost("fake-flat", Usage(1, 1), batch=True)
    t.worst_case("fake-flat", 1, 1, batch=True, input_rate="max_input_side", tier="base")
    assert decimal.getcontext().prec == before.prec
    assert decimal.getcontext().rounding == before.rounding


def test_round_up_is_unaffected_by_a_hostile_caller_context(hostile_context):
    assert round_up_micro(Decimal("0.0000011")) == Decimal("0.000002")


@pytest.mark.parametrize("bad", [-1, -1_000_000, 0.5, 1.0, True, False, "5", None])
@pytest.mark.parametrize(
    "field",
    [
        "input_tokens",
        "output_tokens",
        "cache_write_5m_tokens",
        "cache_write_1h_tokens",
        "cache_read_tokens",
    ],
)
def test_usage_refuses_invalid_counts(field, bad):
    kwargs = {"input_tokens": 1, "output_tokens": 1, field: bad}
    with pytest.raises(InvalidUsage):
        Usage(**kwargs)


def test_usage_accepts_zero_and_large_counts():
    assert Usage(0, 0).prompt_tokens == 0
    assert Usage(10**12, 0).prompt_tokens == 10**12


@pytest.mark.parametrize("bad", [-1, -(10**6), 0.5, True, "1"])
def test_worst_case_refuses_invalid_counts(t, bad):
    kw = {"batch": False, "input_rate": "input", "tier": "base"}
    with pytest.raises(InvalidUsage):
        t.worst_case("fake-flat", bad, 10, **kw)
    with pytest.raises(InvalidUsage):
        t.worst_case("fake-flat", 10, bad, **kw)
    with pytest.raises(InvalidUsage):
        t.worst_case("fake-flat", 10, 10, counted_prompt_tokens=bad, **kw)


def test_base_tier_is_refused_when_the_request_could_be_over_the_threshold(t):
    kw = {"batch": False, "input_rate": "input"}
    with pytest.raises(TierBoundError):
        t.worst_case("fake-tiered", 150_000, 0, tier="base", **kw)
    with pytest.raises(TierBoundError):
        t.worst_case("fake-tiered", 100_001, 0, tier="base", **kw)


def test_base_tier_is_accepted_up_to_and_including_the_threshold(t):
    got = t.worst_case("fake-tiered", 100_000, 0, tier="base", batch=False, input_rate="input")
    assert got == Decimal("0.1")


def test_base_tier_is_accepted_with_a_provider_count_under_the_threshold(t):
    got = t.worst_case(
        "fake-tiered",
        150_000,
        0,
        batch=False,
        input_rate="input",
        tier="base",
        counted_prompt_tokens=30_000,
    )
    assert got == Decimal("0.03")  # 30,000 tokens, not 150,000 bytes


def test_a_provider_count_over_the_threshold_still_refuses_base(t):
    with pytest.raises(TierBoundError):
        t.worst_case(
            "fake-tiered", 10, 0, batch=False, input_rate="input", tier="base",
            counted_prompt_tokens=100_001,
        )  # fmt: skip


def test_upper_tier_is_always_accepted_and_never_below_the_true_cost(t):
    kw = {"batch": False, "input_rate": "input", "tier": "upper"}
    assert t.worst_case("fake-tiered", 100_001, 0, **kw) == Decimal("0.500005")
    usage = Usage(150_000, 1_000)
    cost, tier = t.cost("fake-tiered", usage, batch=False)
    assert tier == "upper"
    assert t.worst_case("fake-tiered", 150_000, 1_000, **kw) >= cost
    assert t.worst_case("fake-tiered", 10, 0, **kw) == Decimal("0.00005")  # small request, upper


def test_flat_model_never_needs_the_tier_rule(t):
    got = t.worst_case("fake-flat", 5_000_000, 0, batch=False, input_rate="input", tier="base")
    assert got == Decimal("5.00")


def test_the_haiku_case_from_review_is_refused_at_base_and_covered_at_upper(real):
    kw = {"batch": False, "input_rate": "input"}
    with pytest.raises(TierBoundError):
        real.worst_case("claude-haiku-5-5", 150_000, 1_000, tier="base", **kw)
    bound = real.worst_case("claude-haiku-5-5", 150_000, 1_000, tier="upper", **kw)
    actual, tier = real.cost("claude-haiku-5-5", Usage(150_000, 1_000), batch=False)
    assert tier == "upper" and actual == Decimal("0.0775") and bound == actual


@settings(
    max_examples=400,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    text=st.text(max_size=40),
    repeat=st.sampled_from([1, 7, 400, 2_600, 5_000, 12_000]),
    cuts=st.tuples(st.floats(0, 1), st.floats(0, 1), st.floats(0, 1)),
    fill=st.floats(0, 1),
    out_cap=st.integers(0, 5_000),
    out_fill=st.floats(0, 1),
    batch=st.booleans(),
    model=st.sampled_from(["fake-flat", "fake-tiered"]),
    tier=st.sampled_from(["base", "upper"]),
    counted_slack=st.one_of(st.none(), st.floats(0, 1)),
)
def test_a_returned_worst_case_is_never_below_the_true_cost(  # COST-02
    text, repeat, cuts, fill, out_cap, out_fill, batch, model, tier, counted_slack
):
    table = load_price_table(FAKE)
    input_bytes = len((text * repeat).encode())  # ASCII and multibyte texts alike
    prompt = int(input_bytes * fill)  # a token is at least one byte
    a, b, c = sorted(int(prompt * x) for x in cuts)
    usage = Usage(
        input_tokens=a,
        cache_write_5m_tokens=b - a,
        cache_write_1h_tokens=c - b,
        cache_read_tokens=prompt - c,
        output_tokens=int(out_cap * out_fill),
    )
    counted = None
    if counted_slack is not None:  # a provider count is at least the real prompt, at most bytes
        counted = prompt + int((input_bytes - prompt) * counted_slack)
    actual, actual_tier = table.cost(model, usage, batch=batch)
    kwargs = {
        "batch": batch,
        "input_rate": "max_input_side",
        "tier": tier,
        "counted_prompt_tokens": counted,
    }
    if model == "fake-flat" and tier == "upper":
        with pytest.raises(Exception, match="upper"):
            table.worst_case(model, input_bytes, out_cap, **kwargs)
        return
    bound_tokens = input_bytes if counted is None else counted
    if model == "fake-tiered" and tier == "base" and bound_tokens > 100_000:
        with pytest.raises(TierBoundError):
            table.worst_case(model, input_bytes, out_cap, **kwargs)
        return
    bound = table.worst_case(model, input_bytes, out_cap, **kwargs)
    assert bound >= actual
    if model == "fake-tiered" and tier == "base":
        assert actual_tier == "base"  # a base bound is only ever returned for a base request
