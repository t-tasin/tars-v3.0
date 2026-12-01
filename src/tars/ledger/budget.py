"""Budget configuration: the credit, the spending lines and the per-agent caps."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from tars.core.yamlio import EXACT_CONTEXT, load_yaml_file, to_money


class BudgetConfigError(Exception):
    """The budget file is malformed."""


class UnknownPurpose(KeyError):
    """A call purpose that no budget line covers."""


def _money(value: object) -> Decimal:
    try:
        return to_money(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from None


Money = Annotated[Decimal, BeforeValidator(_money), Field(ge=0)]


@dataclass(frozen=True)
class AgentCaps:
    per_run_usd: Decimal | None
    per_day_usd: Decimal | None


@dataclass(frozen=True)
class BudgetConfig:
    version: str
    credit_usd: Decimal
    hard_stop_margin_usd: Decimal
    thresholds: tuple[Decimal, ...]
    lines: Mapping[str, Decimal]
    purpose_lines: Mapping[str, str]
    agent_caps: Mapping[str, AgentCaps]
    orphan_ttl: timedelta

    def __post_init__(self) -> None:
        for name in ("lines", "purpose_lines", "agent_caps"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def hard_stop_usd(self) -> Decimal:
        with localcontext(EXACT_CONTEXT):
            return self.credit_usd - self.hard_stop_margin_usd

    def line_for_purpose(self, purpose: str) -> str:
        """The line for a purpose.

        A key ending in "." is a prefix; any other key is a full purpose name and matches only
        itself. An exact key wins, then the longest matching prefix.
        """
        if purpose in self.purpose_lines and not purpose.endswith("."):
            return self.purpose_lines[purpose]
        prefixes = [
            p for p in self.purpose_lines if p.endswith(".") and purpose_matches(p, purpose)
        ]
        if not prefixes:
            raise UnknownPurpose(purpose)
        return self.purpose_lines[max(prefixes, key=len)]


def purpose_matches(key: str, purpose: str) -> bool:
    """The one rule for matching a purpose against a key: a key ending in "." is a prefix,
    any other key is a full purpose name and matches only the identical string."""
    return purpose.startswith(key) if key.endswith(".") else purpose == key


def agent_of(purpose: str) -> str:
    """The agent a purpose belongs to: the text before the first dot."""
    return purpose.split(".", 1)[0]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _RawCaps(_Strict):
    per_run_usd: Money | None = None
    per_day_usd: Money | None = None


class _RawBudget(_Strict):
    version: str
    credit_usd: Money
    hard_stop_margin_usd: Money
    thresholds: list[Money]
    lines: dict[str, Money]
    purpose_lines: dict[str, str]
    agent_caps: dict[str, _RawCaps]
    orphan_ttl_minutes: Annotated[int, Field(gt=0, strict=True)]


# An agent prefix ("autopilot.") or a full purpose name ("sandbox.passthrough"): a non-empty
# agent name, a dot, then anything. A bare word or an empty string would match too much.
_PURPOSE_KEY = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_.-]*$")


def load_budget_config(path: Path) -> BudgetConfig:
    try:
        raw = _RawBudget.model_validate(load_yaml_file(path))
    except (OSError, yaml.YAMLError, ValueError) as exc:  # includes pydantic's ValidationError
        raise BudgetConfigError(f"invalid budget file {path.name}: {exc}") from exc
    if raw.hard_stop_margin_usd >= raw.credit_usd:
        raise BudgetConfigError("the hard-stop margin must be below the credit")
    with localcontext(EXACT_CONTEXT):
        lines_total = sum(raw.lines.values(), Decimal(0))
    if lines_total != raw.credit_usd:
        raise BudgetConfigError("the lines must sum exactly to the credit")
    ts = raw.thresholds
    if any(not 0 < t < 1 for t in ts) or any(a >= b for a, b in zip(ts, ts[1:], strict=False)):
        raise BudgetConfigError("thresholds must be strictly ascending fractions between 0 and 1")
    bad_keys = [k for k in raw.purpose_lines if not _PURPOSE_KEY.fullmatch(k)]
    if bad_keys:
        raise BudgetConfigError(f"purpose keys must be an agent prefix or full name: {bad_keys}")
    unknown = set(raw.purpose_lines.values()) - set(raw.lines)
    if unknown:
        raise BudgetConfigError(f"purposes map to unknown lines: {sorted(unknown)}")
    agents = {agent_of(k) for k in raw.purpose_lines}
    ghosts = set(raw.agent_caps) - agents
    if ghosts:
        raise BudgetConfigError(f"agent caps for agents with no purpose: {sorted(ghosts)}")
    capped_agents = {a for a, c in raw.agent_caps.items() if c.per_run_usd is not None}
    capped_lines = {line for k, line in raw.purpose_lines.items() if agent_of(k) in capped_agents}
    uncapped = sorted(
        {agent_of(k) for k, line in raw.purpose_lines.items() if line in capped_lines}
        - capped_agents
    )
    if uncapped:
        raise BudgetConfigError(
            f"agents {uncapped} share a line with a per-run-capped agent and need a per-run cap"
        )
    return BudgetConfig(
        version=raw.version,
        credit_usd=raw.credit_usd,
        hard_stop_margin_usd=raw.hard_stop_margin_usd,
        thresholds=tuple(raw.thresholds),
        lines=raw.lines,
        purpose_lines=raw.purpose_lines,
        agent_caps={k: AgentCaps(v.per_run_usd, v.per_day_usd) for k, v in raw.agent_caps.items()},
        orphan_ttl=timedelta(minutes=raw.orphan_ttl_minutes),
    )
