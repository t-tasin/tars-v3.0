from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tars.core.yamlio import load_yaml, to_money
from tars.gateway.config import (
    PriceTable,
    PriceTableError,
    PriceTableIncomplete,
    Usage,
    load_price_table,
    round_up_micro,
)

REPO = Path(__file__).resolve().parents[2]
FAKE = REPO / "tests/fixtures/prices_fake.yaml"
SET = {
    "input": "1.00",
    "output": "2.00",
    "cache_write_5m": "1.25",
    "cache_write_1h": "2.00",
    "cache_read": "0.10",
}
UPPER = {
    "input": "5.00",
    "output": "10.00",
    "cache_write_5m": "6.25",
    "cache_write_1h": "10.00",
    "cache_read": "0.50",
}


def write_prices(tmp_path: Path, models: dict, **top) -> Path:
    doc = {
        "version": "fake-2031-01-01",
        "source_url": "https://example.invalid/prices",
        "retrieved_on": "2031-01-01",
        "verified_on": "2031-01-01",
        "batch_multiplier": "0.5",
        "models": models,
    }
    doc.update(top)
    path = tmp_path / "prices.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.fixture(scope="module")
def t() -> PriceTable:
    return load_price_table(FAKE)


FULL = Usage(
    input_tokens=1_000_000,
    output_tokens=1_000_000,
    cache_write_5m_tokens=1_000_000,
    cache_write_1h_tokens=1_000_000,
    cache_read_tokens=1_000_000,
)


def test_cost_uses_each_token_kind(t):  # COST-02
    assert t.cost("fake-flat", FULL, batch=False) == (Decimal("6.35"), "base")


def test_batch_halves_input_and_output_only(t):  # COST-02
    assert t.cost("fake-flat", FULL, batch=True) == (Decimal("4.85"), "base")


def test_at_threshold_stays_base_tier(t):
    assert t.cost("fake-tiered", Usage(100_000, 0), batch=False) == (Decimal("0.1"), "base")


def test_over_threshold_prices_whole_request_at_upper_tier(t):
    assert t.cost("fake-tiered", Usage(100_001, 1_000), batch=False) == (
        Decimal("0.510005"),
        "upper",
    )


def test_cached_tokens_alone_push_request_into_upper_tier(t):
    u = Usage(input_tokens=1_000, output_tokens=1_000, cache_read_tokens=99_500)
    assert u.prompt_tokens == 100_500
    # base tier would have cost 0.01295
    assert t.cost("fake-tiered", u, batch=False) == (Decimal("0.06475"), "upper")


def test_upper_tier_changes_cache_prices_too(t):
    cost = t.cost("fake-tiered", Usage(1, 0, cache_write_5m_tokens=100_000), batch=False)
    assert cost == (Decimal("0.625005"), "upper")


def test_prompt_tokens_counts_every_input_side_kind():
    assert Usage(1, 99, 2, 3, 4).prompt_tokens == 10


def test_cost_is_exact_with_no_rounding(t):
    # 1 token at 1.25 per million is 0.00000125: seven decimals, kept as is
    assert t.cost("fake-flat", Usage(0, 0, cache_write_5m_tokens=1), batch=False)[0] == Decimal(
        "0.00000125"
    )


def test_worst_case_uses_the_tier_it_is_given(t):
    kw = {"batch": False, "input_rate": "input"}
    assert t.worst_case("fake-tiered", 100_001, 0, tier="upper", **kw) == Decimal("0.500005")
    assert t.worst_case("fake-tiered", 100_001, 0, tier="base", **kw) == Decimal("0.100001")


def test_worst_case_adds_output_at_the_output_rate(t):
    got = t.worst_case(
        "fake-flat", 1_000_000, 500_000, batch=False, input_rate="input", tier="base"
    )
    assert got == Decimal("2.0")  # 1.00 input + 1.00 for 500k output tokens at 2.00
    got = t.worst_case("fake-flat", 1_000_000, 500_000, batch=True, input_rate="input", tier="base")
    assert got == Decimal("1.0")


def test_worst_case_input_rates(t):
    def wc(rate, batch=False):
        return t.worst_case("fake-flat", 1_000_000, 0, batch=batch, input_rate=rate, tier="base")

    assert wc("input") == Decimal("1.00")
    assert wc("cache_write_5m") == Decimal("1.25")
    assert wc("max_input_side") == Decimal("2.00")  # the 1 hour cache write is the dearest
    # a batch discount applies to plain input only, so the cache write still sets the maximum
    assert wc("cache_write_5m", batch=True) == Decimal("1.25")
    assert wc("input", batch=True) == Decimal("0.50")


def test_worst_case_refuses_a_tier_the_model_does_not_have(t):
    with pytest.raises(PriceTableError):
        t.worst_case("fake-flat", 10, 10, batch=False, input_rate="input", tier="upper")


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    text=st.text(max_size=40),
    repeat=st.sampled_from([1, 7, 400, 5_000, 12_000]),
    cuts=st.tuples(st.floats(0, 1), st.floats(0, 1), st.floats(0, 1)),
    fill=st.floats(0, 1),
    out_cap=st.integers(0, 5_000),
    out_fill=st.floats(0, 1),
    batch=st.booleans(),
    model=st.sampled_from(["fake-flat", "fake-tiered"]),
)
def test_worst_case_is_never_below_actual(
    text, repeat, cuts, fill, out_cap, out_fill, batch, model
):  # COST-02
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
    assert usage.prompt_tokens == prompt
    actual, tier = table.cost(model, usage, batch=batch)
    bound = table.worst_case(
        model, input_bytes, out_cap, batch=batch, input_rate="max_input_side", tier=tier
    )
    assert bound >= actual


def test_round_up_micro_never_rounds_down():
    assert round_up_micro(Decimal("0.0000011")) == Decimal("0.000002")
    assert round_up_micro(Decimal("0.000001")) == Decimal("0.000001")
    assert round_up_micro(Decimal("1.2500000001")) == Decimal("1.250001")
    assert round_up_micro(Decimal("0")) == Decimal("0.000000")


def test_tier_with_only_one_set_is_rejected(tmp_path):
    models = {"m": {"base": SET, "tier_threshold_tokens": 100_000}}
    with pytest.raises(PriceTableError):
        load_price_table(write_prices(tmp_path, models))
    models = {"m": {"base": SET, "upper": UPPER}}
    with pytest.raises(PriceTableError):
        load_price_table(write_prices(tmp_path, models))


def test_null_price_loads_as_incomplete(tmp_path):
    nulls = dict.fromkeys(SET)
    table = load_price_table(write_prices(tmp_path, {"m": {"base": nulls}}))
    assert not table.is_complete("m")
    with pytest.raises(PriceTableIncomplete):
        table.cost("m", Usage(1, 1), batch=False)
    with pytest.raises(PriceTableIncomplete):
        table.worst_case("m", 1, 1, batch=False, input_rate="input", tier="base")


def test_one_null_price_in_the_upper_set_makes_the_model_incomplete(tmp_path):
    upper = {**UPPER, "cache_read": None}
    models = {"m": {"base": SET, "tier_threshold_tokens": 100_000, "upper": upper}}
    assert not load_price_table(write_prices(tmp_path, models)).is_complete("m")


def test_complete_fixture_models_are_complete(t):
    assert t.is_complete("fake-flat") and t.is_complete("fake-tiered")


def test_unknown_model_is_an_error(t):
    with pytest.raises(PriceTableError):
        t.cost("no-such-model", Usage(1, 1), batch=False)


@pytest.mark.parametrize(
    "patch",
    [
        {"batch_multiplier": "1.5"},
        {"batch_multiplier": "0"},
        {"verified_on": None},
        {"retrieved_on": "not a date"},
        {"surprise": "key"},
    ],
)
def test_malformed_price_file_is_rejected(tmp_path, patch):
    with pytest.raises(PriceTableError):
        load_price_table(write_prices(tmp_path, {"m": {"base": SET}}, **patch))


def test_negative_price_is_rejected(tmp_path):
    with pytest.raises(PriceTableError):
        load_price_table(write_prices(tmp_path, {"m": {"base": {**SET, "input": "-1"}}}))


def test_missing_price_key_is_rejected(tmp_path):
    base = {k: v for k, v in SET.items() if k != "output"}
    with pytest.raises(PriceTableError):
        load_price_table(write_prices(tmp_path, {"m": {"base": base}}))


def test_yaml_numbers_round_trip_as_exact_decimals():
    doc = load_yaml("a: 0.125\nb: 0.1\nc: 2\nd: 1.0e-3\ne: [0.50, 0.75]\n")
    assert doc["a"] == Decimal("0.125") and str(doc["a"]) == "0.125"
    assert doc["b"] == Decimal("0.1") and str(doc["b"]) == "0.1"
    assert doc["c"] == 2 and isinstance(doc["c"], int)
    assert doc["d"] == "1.0e-3"  # an exponent form is never read as a number
    assert doc["e"] == [Decimal("0.50"), Decimal("0.75")]


def test_yaml_loader_never_produces_a_float():
    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield from walk(k)
                yield from walk(v)
        elif isinstance(node, list):
            for v in node:
                yield from walk(v)
        else:
            yield node

    values = list(walk(load_yaml(FAKE.read_text())))
    assert any(isinstance(v, Decimal) for v in values)
    assert not any(isinstance(v, float) for v in values)


@pytest.mark.parametrize("text", [".inf", "-.inf", ".nan"])
def test_yaml_loader_leaves_non_finite_numbers_as_text_that_money_refuses(text):
    value = load_yaml(f"a: {text}\n")["a"]
    assert value == text
    with pytest.raises(ValueError):
        to_money(value)


def test_money_conversion_rejects_a_float_that_got_through():
    with pytest.raises(TypeError):
        to_money(0.1)
    with pytest.raises(TypeError):
        to_money(True)
    assert to_money("0.1") == Decimal("0.1") and to_money(3) == Decimal(3)
    assert to_money(Decimal("0.125")) == Decimal("0.125")


def test_price_table_rejects_a_float_price_built_in_code():
    # a price written as a float never reaches the table through the file loader, but the
    # model layer refuses one all the same
    with pytest.raises(PriceTableError):
        PriceTable.from_document(
            {
                "version": "v",
                "source_url": "https://example.invalid",
                "retrieved_on": date(2031, 1, 1),
                "verified_on": date(2031, 1, 1),
                "batch_multiplier": Decimal("0.5"),
                "models": {"m": {"base": {**SET, "input": 0.1}}},
            }
        )


def test_committed_price_file_is_dated_and_sourced():
    t = load_price_table(REPO / "config/prices/anthropic.yaml")
    assert t.source_url.startswith("https://")
    assert t.retrieved_on is not None and t.verified_on is not None


def test_price_file_has_no_reference_to_private_documents():
    text = (REPO / "config/prices/anthropic.yaml").read_text()
    # the provider's own address legitimately contains a "docs/" path segment
    text = "\n".join(line for line in text.splitlines() if not line.startswith("source_url:"))
    assert "log" not in text.lower() and "docs/" not in text


def test_version_is_read_from_the_file(tmp_path):
    table = load_price_table(write_prices(tmp_path, {"m": {"base": SET}}, version="fake-2031"))
    assert table.version == "fake-2031"


@pytest.fixture(scope="module")
def real() -> PriceTable:
    return load_price_table(REPO / "config/prices/anthropic.yaml")


def test_every_model_is_complete_and_dated(real):
    assert set(real.models) == {
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-fable-5-2",
    }
    assert all(real.is_complete(m) for m in real.models)
    assert real.version == "anthropic-2026-11-30"
    assert real.retrieved_on == real.verified_on == date(2026, 11, 30)
    assert real.source_url == "https://platform.claude.com/docs/en/about-claude/pricing"
    assert real.batch_multiplier == Decimal("0.5")


def test_haiku_is_the_only_tiered_model(real):
    assert real.models["claude-haiku-5-5"].tier_threshold_tokens == 100_000
    assert all(m.tier_threshold_tokens is None for k, m in real.models.items() if "haiku" not in k)


def test_haiku_under_threshold_with_cache_reads(real):
    u = Usage(input_tokens=10_000, output_tokens=2_000, cache_read_tokens=50_000)
    # 10,000*0.10 + 2,000*0.50 + 50,000*0.01 = 1,000 + 1,000 + 500 = 2,500 per million
    assert real.cost("claude-haiku-5-5", u, batch=False) == (Decimal("0.0025"), "base")


def test_haiku_over_threshold_only_because_of_cached_tokens(real):
    u = Usage(input_tokens=1_000, output_tokens=1_000, cache_read_tokens=99_500)
    # prompt 100,500 is over the threshold: 1,000*0.50 + 1,000*2.50 + 99,500*0.05
    # = 500 + 2,500 + 4,975 = 7,975 per million
    assert real.cost("claude-haiku-5-5", u, batch=False) == (Decimal("0.007975"), "upper")


def test_sonnet_batch(real):
    u = Usage(input_tokens=200_000, output_tokens=10_000, cache_read_tokens=100_000)
    # input 200,000*2*0.5 = 200,000; output 10,000*10*0.5 = 50,000; cache read 100,000*0.10
    # is not discounted = 10,000; total 260,000 per million
    assert real.cost("claude-sonnet-5-5", u, batch=True) == (Decimal("0.26"), "base")


def test_remaining_figures(real):
    opus = real.models["claude-opus-5-5"].base
    fable = real.models["claude-fable-5-2"].base
    assert [opus.input_per_mtok, opus.output_per_mtok, opus.cache_write_5m_per_mtok] == [
        Decimal(4),
        Decimal(20),
        Decimal(5),
    ]
    assert [opus.cache_write_1h_per_mtok, opus.cache_read_per_mtok] == [8, Decimal("0.20")]
    assert [fable.input_per_mtok, fable.output_per_mtok, fable.cache_write_5m_per_mtok] == [
        Decimal(8),
        Decimal(40),
        Decimal(10),
    ]
    assert [fable.cache_write_1h_per_mtok, fable.cache_read_per_mtok] == [16, Decimal("0.20")]


def test_cache_write_prices_are_pinned_for_haiku_and_sonnet(real):
    haiku = real.models["claude-haiku-5-5"]
    assert haiku.base.cache_write_5m_per_mtok == Decimal("0.125")
    assert haiku.base.cache_write_1h_per_mtok == Decimal("0.20")
    assert haiku.upper.cache_write_5m_per_mtok == Decimal("0.625")
    assert haiku.upper.cache_write_1h_per_mtok == Decimal("1.00")
    sonnet = real.models["claude-sonnet-5-5"].base
    assert sonnet.cache_write_5m_per_mtok == Decimal("2.50")
    assert sonnet.cache_write_1h_per_mtok == Decimal("4")
