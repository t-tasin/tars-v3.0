"""Configuration mistakes that would silently under-count money must fail loudly."""

from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from tars.core.yamlio import load_yaml, to_money
from tars.gateway.config import (
    ModelPrice,
    PriceSet,
    PriceTableError,
    load_price_table,
)

REPO = Path(__file__).resolve().parents[2]
HEADER = (
    "version: v\nsource_url: https://example.invalid/p\nretrieved_on: 2031-01-01\n"
    "verified_on: 2031-01-01\nbatch_multiplier: 0.5\n"
)
BASE = "{input: 1, output: 2, cache_write_5m: 1.25, cache_write_1h: 2, cache_read: 0.1}"
UPPER = "{input: 5, output: 10, cache_write_5m: 6.25, cache_write_1h: 10, cache_read: 0.5}"


def write_raw(tmp_path: Path, body: str, header: str = HEADER) -> Path:
    path = tmp_path / "prices.yaml"
    path.write_text(header + body)
    return path


def model(base: str = BASE, extra: str = "") -> str:
    return f"models:\n  m:\n    base: {base}\n{extra}"


def test_a_sane_raw_file_loads(tmp_path):
    table = load_price_table(write_raw(tmp_path, model()))
    assert table.is_complete("m")


def test_duplicate_key_in_a_price_set_is_rejected(tmp_path):
    dup = "{input: 1, input: 0.01, output: 2, cache_write_5m: 1, cache_write_1h: 1, cache_read: 1}"
    with pytest.raises(PriceTableError, match="input"):
        load_price_table(write_raw(tmp_path, model(dup)))


def test_duplicate_model_cannot_replace_a_model_with_zero_prices(tmp_path):
    zeros = "{input: 0, output: 0, cache_write_5m: 0, cache_write_1h: 0, cache_read: 0}"
    body = f"models:\n  m:\n    base: {BASE}\n  m:\n    base: {zeros}\n"
    with pytest.raises(PriceTableError, match="m"):
        load_price_table(write_raw(tmp_path, body))


def test_duplicate_top_level_key_is_rejected(tmp_path):
    with pytest.raises(PriceTableError, match="version"):
        load_price_table(write_raw(tmp_path, model(), header=HEADER + "version: other\n"))


def test_loader_names_the_duplicate_key_and_line():
    with pytest.raises(yaml.YAMLError, match=r"duplicate key 'a'.*line 3"):
        load_yaml("x:\n  a: 1\n  a: 2\n")


def test_duplicate_keys_are_rejected_at_any_depth():
    with pytest.raises(yaml.YAMLError, match="duplicate key 'c'"):
        load_yaml("a:\n  b:\n    - {c: 1, c: 2}\n")


@pytest.mark.parametrize("written", ["010", "1:30", "0x10", "1_000", "1e3", ".5", "1.", "0b11"])
def test_non_plain_number_notation_is_rejected_for_prices(tmp_path, written):
    base = f"{{input: {written}, output: 2, cache_write_5m: 1, cache_write_1h: 1, cache_read: 1}}"
    with pytest.raises(PriceTableError):
        load_price_table(write_raw(tmp_path, model(base)))


@pytest.mark.parametrize("written", ["010", "1:30", "0x10", "1_000", "1e3", ".5", "1.", ".inf"])
def test_non_plain_number_notation_is_rejected_by_to_money(written):
    value = load_yaml(f"a: {written}\n")["a"]
    assert isinstance(value, str)  # never read as a number of some other base
    with pytest.raises(ValueError, match="plain decimal"):
        to_money(value)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("0.10", "0.10"),
        ("10", "10"),
        ("0", "0"),
        ("-3.5", "-3.5"),
        ("+2", "2"),
        ("100.001", "100.001"),
    ],
)
def test_plain_decimal_notation_is_accepted(written, expected):
    assert to_money(load_yaml(f"a: {written}\n")["a"]) == Decimal(expected)
    assert to_money(written) == Decimal(expected)


def test_threshold_in_non_plain_notation_is_rejected(tmp_path):
    extra = f"    tier_threshold_tokens: 0x186A0\n    upper: {UPPER}\n"
    with pytest.raises(PriceTableError):
        load_price_table(write_raw(tmp_path, model(extra=extra)))


@pytest.mark.parametrize(
    "zero_key", ["input", "output", "cache_write_5m", "cache_write_1h", "cache_read"]
)
def test_a_zero_price_is_rejected(tmp_path, zero_key):
    prices = {"input": 1, "output": 2, "cache_write_5m": 1, "cache_write_1h": 1, "cache_read": 1}
    prices[zero_key] = 0
    base = "{" + ", ".join(f"{k}: {v}" for k, v in prices.items()) + "}"
    with pytest.raises(PriceTableError):
        load_price_table(write_raw(tmp_path, model(base)))


@pytest.mark.parametrize(
    "key", ["input", "output", "cache_write_5m", "cache_write_1h", "cache_read"]
)
def test_an_upper_price_below_its_base_price_is_rejected(tmp_path, key):
    base = yaml.safe_load(BASE)
    upper = {**yaml.safe_load(UPPER), key: base[key] / 2}
    upper_text = "{" + ", ".join(f"{k}: {v}" for k, v in upper.items()) + "}"
    extra = f"    tier_threshold_tokens: 100000\n    upper: {upper_text}\n"
    with pytest.raises(PriceTableError, match=key):
        load_price_table(write_raw(tmp_path, model(extra=extra)))


def test_an_upper_price_equal_to_its_base_price_is_accepted(tmp_path):
    extra = f"    tier_threshold_tokens: 100000\n    upper: {BASE}\n"
    assert load_price_table(write_raw(tmp_path, model(extra=extra))).is_complete("m")


@pytest.mark.parametrize("threshold", ["0", "-5", "1.5", "'100'", "true"])
def test_threshold_must_be_a_positive_integer(tmp_path, threshold):
    extra = f"    tier_threshold_tokens: {threshold}\n    upper: {UPPER}\n"
    with pytest.raises(PriceTableError):
        load_price_table(write_raw(tmp_path, model(extra=extra)))


@pytest.mark.parametrize("multiplier", ["0", "-0.5", "1.01", "2", "'x'"])
def test_batch_multiplier_must_be_in_zero_exclusive_one_inclusive(tmp_path, multiplier):
    header = HEADER.replace("batch_multiplier: 0.5", f"batch_multiplier: {multiplier}")
    with pytest.raises(PriceTableError):
        load_price_table(write_raw(tmp_path, model(), header=header))


@pytest.mark.parametrize("multiplier", ["1", "1.0", "0.5", "0.01"])
def test_batch_multiplier_in_range_is_accepted(tmp_path, multiplier):
    header = HEADER.replace("batch_multiplier: 0.5", f"batch_multiplier: {multiplier}")
    assert load_price_table(
        write_raw(tmp_path, model(), header=header)
    ).batch_multiplier == Decimal(multiplier)


def test_model_price_itself_enforces_threshold_and_upper_together():
    ps = PriceSet(*[Decimal(1)] * 5)
    with pytest.raises(PriceTableError):
        ModelPrice(base=ps, tier_threshold_tokens=100)
    with pytest.raises(PriceTableError):
        ModelPrice(base=ps, upper=ps)
    with pytest.raises(PriceTableError):
        ModelPrice(base=ps, tier_threshold_tokens=0, upper=ps)
    assert ModelPrice(base=ps).tier_threshold_tokens is None


def test_price_set_itself_refuses_zero_negative_and_non_decimal():
    with pytest.raises(PriceTableError):
        PriceSet(Decimal(0), *[Decimal(1)] * 4)
    with pytest.raises(PriceTableError):
        PriceSet(Decimal(-1), *[Decimal(1)] * 4)
    with pytest.raises(PriceTableError):
        PriceSet(0.5, *[Decimal(1)] * 4)  # type: ignore[arg-type]


def test_the_committed_files_still_load():
    assert load_price_table(REPO / "config/prices/anthropic.yaml").is_complete("claude-haiku-5-5")
