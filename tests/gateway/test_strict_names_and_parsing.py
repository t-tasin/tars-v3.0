import decimal
from datetime import date
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import pytest

from tars.core.yamlio import to_money
from tars.gateway.config import (
    PriceSet,
    PriceTable,
    PriceTableError,
    load_price_table,
)

REPO = Path(__file__).resolve().parents[2]
FAKE = REPO / "tests/fixtures/prices_fake.yaml"
HEADER = (
    "version: v\nsource_url: https://example.invalid/p\nretrieved_on: 2031-01-01\n"
    "verified_on: 2031-01-01\nbatch_multiplier: 0.5\n"
)


@pytest.fixture(scope="module")
def t():
    return load_price_table(FAKE)


@pytest.mark.parametrize(
    "rate", ["cache_write_1h", "cache_read", "Input", "", "max_input", None, 1]
)
def test_unknown_input_rate_is_refused_naming_the_accepted_values(t, rate):
    with pytest.raises(ValueError, match="max_input_side"):
        t.worst_case("fake-flat", 10, 10, batch=True, input_rate=rate, tier="base")


@pytest.mark.parametrize("tier", ["Upper", "BASE", "", "high", None, True])
def test_unknown_tier_is_refused(t, tier):
    with pytest.raises(ValueError, match="upper"):
        t.worst_case("fake-tiered", 10, 10, batch=False, input_rate="input", tier=tier)


@pytest.mark.parametrize("rate", ["input", "cache_write_5m", "max_input_side"])
@pytest.mark.parametrize("tier", ["base", "upper"])
def test_the_accepted_names_still_work(t, rate, tier):
    assert t.worst_case("fake-tiered", 10, 10, batch=False, input_rate=rate, tier=tier) > 0


@pytest.mark.parametrize("text", ["0.10\n", "1\n", "\n1", " 1", "1 ", "0.10\r\n"])
def test_money_with_stray_whitespace_or_newline_is_refused(text):
    with pytest.raises(ValueError, match="plain decimal"):
        to_money(text)


@pytest.mark.parametrize("digits", [13, 20])
def test_too_many_fractional_digits_are_refused_at_load(tmp_path, digits):
    path = tmp_path / "p.yaml"
    price = "0." + "1" * digits
    path.write_text(
        HEADER + f"models:\n  m:\n    base: {{input: {price}, output: 1, cache_write_5m: 1,"
        " cache_write_1h: 1, cache_read: 1}\n"
    )
    with pytest.raises(PriceTableError, match="digits"):
        load_price_table(path)


def test_twelve_fractional_and_eighteen_integer_digits_are_accepted():
    assert to_money("0." + "1" * 12) == Decimal("0." + "1" * 12)
    assert to_money("9" * 18) == Decimal("9" * 18)


@pytest.mark.parametrize("text", ["0." + "1" * 13, "1" * 19, "1" + "0" * 18 + ".5"])
def test_money_digit_limits(text):
    with pytest.raises(ValueError, match="digits"):
        to_money(text)


def test_too_many_integer_digits_are_refused_at_load(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(
        HEADER + f"models:\n  m:\n    base: {{input: {'9' * 19}, output: 1, cache_write_5m: 1,"
        " cache_write_1h: 1, cache_read: 1}\n"
    )
    with pytest.raises(PriceTableError, match="digits"):
        load_price_table(path)


def _table(multiplier):
    return PriceTable(
        "v", "https://example.invalid", date(2031, 1, 1), date(2031, 1, 1), multiplier
    )


@pytest.mark.parametrize(
    "bad", [0.5, "0.5", 1, None, Decimal("NaN"), Decimal("Infinity"), Decimal("0"), Decimal("1.5")]
)
def test_price_table_built_directly_refuses_a_bad_multiplier(bad):
    with pytest.raises(PriceTableError):
        _table(bad)


def test_price_table_built_directly_refuses_an_overlong_multiplier():
    with pytest.raises(PriceTableError, match="digits"):
        _table(Decimal("0." + "5" * 13))


def test_price_set_refuses_an_overlong_price():
    with pytest.raises(PriceTableError, match="digits"):
        PriceSet(Decimal("0." + "1" * 13), *[Decimal(1)] * 4)


def test_loading_works_under_a_hostile_caller_context():
    ctx = decimal.Context(prec=4, rounding=ROUND_DOWN, traps=[])
    with decimal.localcontext(ctx):
        table = load_price_table(FAKE)
    assert table.batch_multiplier == Decimal("0.5")
