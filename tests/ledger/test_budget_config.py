from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from tars.ledger.budget import (
    AgentCaps,
    BudgetConfigError,
    UnknownPurpose,
    agent_of,
    load_budget_config,
)

REPO = Path(__file__).resolve().parents[2]
BUDGET = REPO / "config/budget.yaml"


def write_budget(tmp_path: Path, **patch) -> Path:
    doc = {
        "version": "fake-1",
        "credit_usd": "100",
        "hard_stop_margin_usd": "3",
        "thresholds": ["0.50", "0.90"],
        "lines": {"a": "60", "b": "40"},
        "purpose_lines": {"x.": "a", "x.y.": "b"},
        "agent_caps": {},
        "orphan_ttl_minutes": 15,
    }
    doc.update(patch)
    path = tmp_path / "budget.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_budget_lines_match_spec_and_sum_to_credit():  # COST-06
    c = load_budget_config(BUDGET)
    assert c.lines == {
        "autopilot_live": 35,
        "replay_evaluations": 30,
        "experiments": 15,
        "trader": 10,
        "reserve": 10,
    }
    assert sum(c.lines.values()) == c.credit_usd == 100
    assert c.hard_stop_usd == Decimal("97")
    assert c.agent_caps["autopilot"].per_run_usd == 2
    assert c.agent_caps["sandbox"].per_run_usd == 2  # shares Autopilot's line, so its cap


def test_budget_file_values():
    c = load_budget_config(BUDGET)
    assert c.version == "2026-11-30.1"
    assert c.hard_stop_margin_usd == 3
    assert c.thresholds == (Decimal("0.50"), Decimal("0.75"), Decimal("0.90"))
    assert c.agent_caps["autopilot"] == AgentCaps(per_run_usd=Decimal(2), per_day_usd=None)
    assert c.agent_caps["sandbox"] == AgentCaps(per_run_usd=Decimal(2), per_day_usd=None)
    assert c.orphan_ttl == timedelta(minutes=15)
    assert all(isinstance(v, Decimal) for v in c.lines.values())


def test_budget_file_carries_no_cycle_dates():
    assert "cycle" not in BUDGET.read_text().lower()


@pytest.mark.parametrize(
    ("purpose", "line"),
    [
        ("autopilot.fix", "autopilot_live"),
        ("trader.signal", "trader"),
        ("eval.replay", "replay_evaluations"),
        ("experiment.x", "experiments"),
        ("core.summarise", "experiments"),
        ("sandbox.passthrough", "autopilot_live"),
    ],
)
def test_purposes_map_to_lines(purpose, line):
    assert load_budget_config(BUDGET).line_for_purpose(purpose) == line


@pytest.mark.parametrize("purpose", ["", "autopilot", "sandbox.other", "unknown.thing", "Trader.x"])
def test_unmapped_purpose_raises(purpose):
    with pytest.raises(UnknownPurpose):
        load_budget_config(BUDGET).line_for_purpose(purpose)


@pytest.mark.parametrize(
    "purpose",
    ["sandbox.passthrough.debug", "sandbox.passthroughX", "sandbox.pass", "sandbox.passthrough."],
)
def test_full_purpose_key_matches_only_itself(purpose):
    with pytest.raises(UnknownPurpose):
        load_budget_config(BUDGET).line_for_purpose(purpose)


def test_exact_key_beats_a_prefix(tmp_path):
    path = write_budget(tmp_path, purpose_lines={"x.": "a", "x.y": "b"})
    c = load_budget_config(path)
    assert c.line_for_purpose("x.y") == "b"
    assert c.line_for_purpose("x.yz") == "a"
    assert c.line_for_purpose("x.y.z") == "a"


def test_longest_prefix_wins(tmp_path):
    c = load_budget_config(write_budget(tmp_path))
    assert c.line_for_purpose("x.z") == "a"
    assert c.line_for_purpose("x.y.z") == "b"


def test_agent_of_is_text_before_first_dot():
    assert agent_of("autopilot.fix.retry") == "autopilot"
    assert agent_of("core") == "core"
    assert agent_of("sandbox.passthrough") == "sandbox"


@pytest.mark.parametrize(
    "patch",
    [
        {"purpose_lines": {"x.": "missing"}},
        {"hard_stop_margin_usd": "100"},
        {"thresholds": ["0.9", "0.5"]},
        {"thresholds": ["1.5"]},
        {"lines": {"a": "-1"}},
        {"orphan_ttl_minutes": 0},
        {"surprise": 1},
    ],
)
def test_malformed_budget_is_rejected(tmp_path, patch):
    with pytest.raises(BudgetConfigError):
        load_budget_config(write_budget(tmp_path, **patch))


def test_budget_money_is_read_exactly(tmp_path):
    path = tmp_path / "b.yaml"
    path.write_text(
        "version: v\ncredit_usd: 100.10\nhard_stop_margin_usd: 3\nthresholds: [0.1]\n"
        "lines: {a: 100.10}\npurpose_lines: {}\nagent_caps: {}\norphan_ttl_minutes: 1\n"
    )
    c = load_budget_config(path)
    assert c.credit_usd == Decimal("100.10") and c.lines["a"] == Decimal("100.10")
    assert c.thresholds == (Decimal("0.1"),)
