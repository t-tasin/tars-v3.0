from datetime import UTC, timedelta
from decimal import Decimal

import pytest

from tars.ledger.budget import BudgetConfigError, load_budget_config
from tars.ledger.cycle import load_cycle_config
from tests.ledger.test_budget_config import BUDGET, write_budget
from tests.ledger.test_cycle import FIRST


@pytest.mark.parametrize(
    "patch",
    [
        {"lines": {"a": "100", "b": "100", "c": "100"}},  # sums to 300
        {"lines": {"a": "60", "b": "39.999999"}},  # a hair under the credit
        {"lines": {"a": "60", "b": "40.000001"}},  # a hair over
    ],
)
def test_lines_must_sum_exactly_to_the_credit(tmp_path, patch):
    with pytest.raises(BudgetConfigError, match="sum"):
        load_budget_config(write_budget(tmp_path, **patch))


@pytest.mark.parametrize(
    "thresholds",
    [["0.5", "0.5"], ["0.9", "0.5"], ["0", "0.5"], ["1", "0.5"], ["0.5", "1"], ["-0.1"], ["1.5"]],
)
def test_thresholds_must_be_strictly_ascending_fractions_between_zero_and_one(tmp_path, thresholds):
    with pytest.raises(BudgetConfigError, match="thresholds"):
        load_budget_config(write_budget(tmp_path, thresholds=thresholds))


@pytest.mark.parametrize("key", ["", ".", "autopilot", ".x", "a b.", "x y.z"])
def test_purpose_keys_must_be_an_agent_prefix_or_a_full_purpose_name(tmp_path, key):
    with pytest.raises(BudgetConfigError, match="purpose"):
        load_budget_config(write_budget(tmp_path, purpose_lines={key: "a"}))


def test_empty_prefix_cannot_act_as_a_catch_all(tmp_path):
    with pytest.raises(BudgetConfigError, match="purpose"):
        load_budget_config(write_budget(tmp_path, purpose_lines={"": "a", "x.": "b"}))


def test_agent_caps_must_name_an_agent_of_some_purpose(tmp_path):
    caps = {"ghost": {"per_run_usd": "2", "per_day_usd": None}}
    with pytest.raises(BudgetConfigError, match="ghost"):
        load_budget_config(write_budget(tmp_path, agent_caps=caps))


def test_agent_caps_for_a_known_agent_are_accepted(tmp_path):
    caps = {"x": {"per_run_usd": "2", "per_day_usd": None}}
    c = load_budget_config(write_budget(tmp_path, agent_caps=caps))
    assert c.agent_caps["x"].per_run_usd == Decimal(2)


def test_agent_of_a_full_purpose_name_key_counts_as_known(tmp_path):
    caps = {"sandbox": {"per_run_usd": "1", "per_day_usd": None}}
    path = write_budget(tmp_path, purpose_lines={"sandbox.passthrough": "a"}, agent_caps=caps)
    assert "sandbox" in load_budget_config(path).agent_caps


@pytest.mark.parametrize("margin", ["-1", "100", "101"])
def test_margin_must_be_non_negative_and_below_the_credit(tmp_path, margin):
    with pytest.raises(BudgetConfigError):
        load_budget_config(write_budget(tmp_path, hard_stop_margin_usd=margin))


def test_zero_margin_is_accepted(tmp_path):
    c = load_budget_config(write_budget(tmp_path, hard_stop_margin_usd="0"))
    assert c.hard_stop_usd == 100


def test_budget_file_with_a_repeated_key_is_rejected(tmp_path):
    path = tmp_path / "b.yaml"
    path.write_text(BUDGET.read_text() + "credit_usd: 1\n")
    with pytest.raises(BudgetConfigError, match="credit_usd") as info:
        load_budget_config(path)
    assert info.value.__cause__ is not None


def test_missing_budget_file_is_a_budget_error_with_cause(tmp_path):
    with pytest.raises(BudgetConfigError) as info:
        load_budget_config(tmp_path / "nope.yaml")
    assert isinstance(info.value.__cause__, OSError)


def test_budget_mappings_are_read_only():
    c = load_budget_config(BUDGET)
    with pytest.raises(TypeError):
        c.lines["trader"] = Decimal(0)  # type: ignore[index]
    with pytest.raises(TypeError):
        c.purpose_lines["x."] = "trader"  # type: ignore[index]
    with pytest.raises(TypeError):
        c.agent_caps["x"] = c.agent_caps["autopilot"]  # type: ignore[index]
    assert c.lines["trader"] == 10


def test_cycle_config_is_stored_as_utc():
    env = {**FIRST, "TARS_CYCLE_END_AT": "2031-04-04T19:00:00-05:00"}  # midnight UTC on the 5th
    c = load_cycle_config(env)
    assert c.end_at.tzinfo is UTC and c.end_at.utcoffset() == timedelta(0)
    assert c.start_at.tzinfo is UTC
    assert c.current_bounds().end.isoformat() == "2031-04-05T00:00:00+00:00"


def test_cycle_end_given_with_an_offset_must_still_be_midnight_utc():
    from tars.ledger.cycle import CycleConfigError

    env = {**FIRST, "TARS_CYCLE_END_AT": "2031-04-05T00:00:00-05:00"}
    with pytest.raises(CycleConfigError):
        load_cycle_config(env)


def test_purpose_key_with_a_trailing_newline_is_refused(tmp_path):
    with pytest.raises(BudgetConfigError, match="purpose"):
        load_budget_config(write_budget(tmp_path, purpose_lines={"x.\n": "a"}))


def test_line_sum_check_is_exact_under_a_hostile_caller_context(tmp_path):
    import decimal

    path = write_budget(tmp_path, lines={"a": "60", "b": "40.000001"})
    ctx = decimal.Context(prec=4, rounding=decimal.ROUND_DOWN, traps=[])
    with decimal.localcontext(ctx), pytest.raises(BudgetConfigError, match="sum"):
        load_budget_config(path)


def test_hard_stop_is_exact_under_a_hostile_caller_context(tmp_path):
    import decimal

    path = write_budget(tmp_path, credit_usd="100.123456", lines={"a": "60.123456", "b": "40"})
    c = load_budget_config(path)
    ctx = decimal.Context(prec=4, rounding=decimal.ROUND_DOWN, traps=[])
    with decimal.localcontext(ctx):
        assert c.hard_stop_usd == Decimal("97.123456")


def test_an_agent_sharing_a_line_with_a_run_capped_agent_needs_its_own_run_cap(tmp_path):
    purposes = {"autopilot.": "a", "sandbox.passthrough": "a", "x.": "b"}
    caps = {"autopilot": {"per_run_usd": "2", "per_day_usd": None}}
    with pytest.raises(BudgetConfigError, match="sandbox"):
        load_budget_config(write_budget(tmp_path, purpose_lines=purposes, agent_caps=caps))
    caps["sandbox"] = {"per_run_usd": "2", "per_day_usd": None}
    loaded = load_budget_config(write_budget(tmp_path, purpose_lines=purposes, agent_caps=caps))
    assert loaded.agent_caps["sandbox"].per_run_usd == Decimal(2)


def test_a_per_day_cap_alone_does_not_satisfy_the_shared_line_rule(tmp_path):
    purposes = {"autopilot.": "a", "sandbox.passthrough": "a"}
    caps = {
        "autopilot": {"per_run_usd": "2", "per_day_usd": None},
        "sandbox": {"per_run_usd": None, "per_day_usd": "5"},
    }
    with pytest.raises(BudgetConfigError, match="sandbox"):
        load_budget_config(write_budget(tmp_path, purpose_lines=purposes, agent_caps=caps))
