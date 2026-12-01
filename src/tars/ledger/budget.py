"""Budget configuration: the credit, the spending lines and the per-agent caps."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from tars.core.yamlio import load_yaml_file, to_money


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
    lines: dict[str, Decimal]
    purpose_lines: dict[str, str]
    agent_caps: dict[str, AgentCaps]
    orphan_ttl: timedelta

    @property
    def hard_stop_usd(self) -> Decimal:
        return self.credit_usd - self.hard_stop_margin_usd

    def line_for_purpose(self, purpose: str) -> str:
        """The line of the longest matching prefix in `purpose_lines`."""
        matches = [p for p in self.purpose_lines if purpose.startswith(p)]
        if not matches:
            raise UnknownPurpose(purpose)
        return self.purpose_lines[max(matches, key=len)]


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


def load_budget_config(path: Path) -> BudgetConfig:
    try:
        raw = _RawBudget.model_validate(load_yaml_file(path))
    except Exception as exc:  # unreadable file, bad YAML, or a validation failure
        if isinstance(exc, ValidationError | ValueError | OSError):
            raise BudgetConfigError(f"invalid budget file: {exc}") from None
        raise BudgetConfigError(f"invalid budget file: {type(exc).__name__}") from None
    if raw.hard_stop_margin_usd >= raw.credit_usd:
        raise BudgetConfigError("the hard-stop margin must be below the credit")
    if any(not 0 < t < 1 for t in raw.thresholds) or raw.thresholds != sorted(raw.thresholds):
        raise BudgetConfigError("thresholds must be ascending fractions between 0 and 1")
    unknown = set(raw.purpose_lines.values()) - set(raw.lines)
    if unknown:
        raise BudgetConfigError(f"purposes map to unknown lines: {sorted(unknown)}")
    return BudgetConfig(
        version=raw.version,
        credit_usd=raw.credit_usd,
        hard_stop_margin_usd=raw.hard_stop_margin_usd,
        thresholds=tuple(raw.thresholds),
        lines=dict(raw.lines),
        purpose_lines=dict(raw.purpose_lines),
        agent_caps={k: AgentCaps(v.per_run_usd, v.per_day_usd) for k, v in raw.agent_caps.items()},
        orphan_ttl=timedelta(minutes=raw.orphan_ttl_minutes),
    )
