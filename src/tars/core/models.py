"""ORM classes for every core table.

Money is NUMERIC(14,6) and maps to decimal.Decimal; every timestamp is timezone-aware UTC.
The migrations are the source of truth for the schema; a test keeps these classes in step.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Double,
    FetchedValue,
    Integer,
    Numeric,
    SmallInteger,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from tars.core.db import Base

Usd = Numeric(14, 6)
Ts = DateTime(timezone=True)
NOW = func.now()
ZERO = text("0")


def _pk() -> Mapped[UUID]:
    return mapped_column(primary_key=True, default=uuid4, server_default=func.gen_random_uuid())


def _created() -> Mapped[datetime]:
    return mapped_column(Ts, server_default=NOW)


class EventRow(Base):
    __tablename__ = "events"

    # BIGSERIAL in the migration: the database assigns it, so it is omitted from the INSERT
    # and returned afterwards.
    seq: Mapped[int] = mapped_column(BigInteger, unique=True, server_default=FetchedValue())
    id: Mapped[UUID] = _pk()
    v: Mapped[int] = mapped_column(SmallInteger, server_default=text("1"))
    type: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))
    run_id: Mapped[UUID | None]
    trace_id: Mapped[str] = mapped_column(CHAR(32))
    created_at: Mapped[datetime] = _created()


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[UUID] = _pk()
    purpose: Mapped[str] = mapped_column(Text)
    spec: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))
    status: Mapped[str] = mapped_column(Text, server_default="queued")
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    reserved_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    actual_usd: Mapped[Decimal | None] = mapped_column(Usd)
    host: Mapped[str | None] = mapped_column(Text)
    run_id: Mapped[UUID | None]
    budget_line: Mapped[str | None] = mapped_column(Text)
    claimed_at: Mapped[datetime | None] = mapped_column(Ts)
    attempts: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = _created()


class ApprovalRow(Base):
    __tablename__ = "approvals"

    id: Mapped[UUID] = _pk()
    action: Mapped[str] = mapped_column(Text)
    tier: Mapped[str] = mapped_column(Text)
    subject: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="pending")
    expires_at: Mapped[datetime | None] = mapped_column(Ts)
    decided_at: Mapped[datetime | None] = mapped_column(Ts)
    decided_by: Mapped[str | None] = mapped_column(Text)
    run_id: Mapped[UUID | None]
    requested_by: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()


class RunRow(Base):
    __tablename__ = "runs"

    id: Mapped[UUID] = _pk()
    agent: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    subject_ref: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="running")
    started_at: Mapped[datetime] = mapped_column(Ts, server_default=NOW)
    ended_at: Mapped[datetime | None] = mapped_column(Ts)
    total_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    config_hash: Mapped[str | None] = mapped_column(Text)


class RunStageRow(Base):
    __tablename__ = "run_stages"

    id: Mapped[UUID] = _pk()
    run_id: Mapped[UUID]
    stage: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(Ts, server_default=NOW)
    ended_at: Mapped[datetime | None] = mapped_column(Ts)
    stop_reason: Mapped[str | None] = mapped_column(Text)
    trace_id: Mapped[str | None] = mapped_column(CHAR(32))


class LlmCallRow(Base):
    __tablename__ = "llm_calls"

    id: Mapped[UUID] = _pk()
    run_id: Mapped[UUID | None]
    purpose: Mapped[str] = mapped_column(Text)
    provider: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    alias: Mapped[str | None] = mapped_column(Text)
    tokens_in: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    tokens_out: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    cache_write: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    cache_write_1h: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    cache_read: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    batch: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    price_version: Mapped[str] = mapped_column(Text)
    price_tier: Mapped[str] = mapped_column(Text, server_default="base")
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    ttft_ms: Mapped[int | None] = mapped_column(Integer)
    tokens_per_second: Mapped[float | None] = mapped_column(Double)
    prompt_hash: Mapped[str | None] = mapped_column(Text)
    trace_id: Mapped[str] = mapped_column(CHAR(32))
    status: Mapped[str] = mapped_column(Text)
    reservation_id: Mapped[UUID | None]
    escalated_from: Mapped[str | None] = mapped_column(Text)
    budget_line: Mapped[str | None] = mapped_column(Text)
    service: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()


class BudgetConfigRow(Base):
    __tablename__ = "budget_config"

    version: Mapped[str] = mapped_column(Text, primary_key=True)
    credit_usd: Mapped[Decimal] = mapped_column(Usd)
    hard_stop_margin_usd: Mapped[Decimal] = mapped_column(Usd)
    lines: Mapped[dict[str, Any]] = mapped_column(JSONB)
    agent_caps: Mapped[dict[str, Any]] = mapped_column(JSONB)
    thresholds: Mapped[list[Any]] = mapped_column(JSONB)
    cycle_start_day: Mapped[int] = mapped_column(SmallInteger)
    applied_at: Mapped[datetime] = mapped_column(Ts, server_default=NOW)


class BudgetCycleRow(Base):
    __tablename__ = "budget_cycles"

    cycle_start: Mapped[datetime] = mapped_column(Ts, primary_key=True)
    cycle_end: Mapped[datetime] = mapped_column(Ts)
    confirmed: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    confirmed_by_action: Mapped[UUID | None]
    proposed_at: Mapped[datetime | None] = mapped_column(Ts)
    config_version: Mapped[str | None] = mapped_column(Text)
    credit_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    hard_stop_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    reserved_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    spent_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)


class BudgetLineRow(Base):
    __tablename__ = "budget_lines"

    cycle_start: Mapped[datetime] = mapped_column(Ts, primary_key=True)
    line: Mapped[str] = mapped_column(Text, primary_key=True)
    cap_usd: Mapped[Decimal] = mapped_column(Usd)
    reserved_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    spent_usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)


class BudgetReservationRow(Base):
    __tablename__ = "budget_reservations"

    id: Mapped[UUID] = _pk()
    line: Mapped[str] = mapped_column(Text)
    run_id: Mapped[UUID | None]
    reserved_usd: Mapped[Decimal] = mapped_column(Usd)
    settled_usd: Mapped[Decimal | None] = mapped_column(Usd)
    state: Mapped[str] = mapped_column(Text, server_default="open")
    cycle_start: Mapped[datetime] = mapped_column(Ts)
    agent: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()
    settled_at: Mapped[datetime | None] = mapped_column(Ts)


class BudgetCapRaiseRow(Base):
    __tablename__ = "budget_cap_raises"

    id: Mapped[UUID] = _pk()
    cycle_start: Mapped[datetime] = mapped_column(Ts)
    line: Mapped[str | None] = mapped_column(Text)
    amount_usd: Mapped[Decimal] = mapped_column(Usd)
    control_action_id: Mapped[UUID]
    created_at: Mapped[datetime] = _created()


class ProviderBlockRow(Base):
    __tablename__ = "provider_blocks"

    id: Mapped[UUID] = _pk()
    cycle_start: Mapped[datetime] = mapped_column(Ts)
    kind: Mapped[str] = mapped_column(Text)
    http_status: Mapped[int] = mapped_column(Integer)
    provider_message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()
    cleared_at: Mapped[datetime | None] = mapped_column(Ts)
    cleared_by_action: Mapped[UUID | None]


class UsageReconciliationRow(Base):
    __tablename__ = "usage_reconciliations"

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(Text, primary_key=True)
    ledger_usd: Mapped[Decimal] = mapped_column(Usd)
    provider_usd: Mapped[Decimal] = mapped_column(Usd)
    delta: Mapped[Decimal] = mapped_column(Usd)
    delta_ratio: Mapped[Decimal | None] = mapped_column(Usd)
    settled: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    data_refreshed_at: Mapped[datetime | None] = mapped_column(Ts)
    revisions: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    first_read_at: Mapped[datetime | None] = mapped_column(Ts)
    last_read_at: Mapped[datetime | None] = mapped_column(Ts)
    alerted: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))


class NotificationRow(Base):
    __tablename__ = "notifications"

    id: Mapped[UUID] = _pk()
    kind: Mapped[str] = mapped_column(Text)
    threshold: Mapped[Decimal | None] = mapped_column(Usd)
    cycle_start: Mapped[datetime | None] = mapped_column(Ts)
    sent_at: Mapped[datetime | None] = mapped_column(Ts)
    delivery_status: Mapped[str] = mapped_column(Text, server_default="pending")
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))
    attempts: Mapped[int] = mapped_column(Integer, server_default=ZERO)
    last_error: Mapped[str | None] = mapped_column(Text)
    source_event_seq: Mapped[int | None] = mapped_column(BigInteger, unique=True)


class PromptVersionRow(Base):
    __tablename__ = "prompt_versions"

    hash: Mapped[str] = mapped_column(Text, primary_key=True)
    purpose: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()


class RunTokenRow(Base):
    __tablename__ = "run_tokens"

    token_sha256: Mapped[str] = mapped_column(Text, primary_key=True)
    run_id: Mapped[UUID]
    purpose: Mapped[str] = mapped_column(Text)
    budget_line: Mapped[str] = mapped_column(Text)
    run_cap_usd: Mapped[Decimal] = mapped_column(Usd)
    expires_at: Mapped[datetime] = mapped_column(Ts)
    revoked_at: Mapped[datetime | None] = mapped_column(Ts)


class ConfigSnapshotRow(Base):
    __tablename__ = "config_snapshots"

    hash: Mapped[str] = mapped_column(Text, primary_key=True)
    prompt_hashes: Mapped[list[Any]] = mapped_column(JSONB)
    models: Mapped[dict[str, Any]] = mapped_column(JSONB)
    harness_flags: Mapped[dict[str, Any]] = mapped_column(JSONB)
    code_commit: Mapped[str] = mapped_column(Text)
    dataset_version: Mapped[str] = mapped_column(Text)


class ExperimentRow(Base):
    __tablename__ = "experiments"

    id: Mapped[UUID] = _pk()
    hypothesis: Mapped[str] = mapped_column(Text)
    variable: Mapped[str] = mapped_column(Text)
    config_hash: Mapped[str] = mapped_column(Text)
    dataset_version: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(Ts, server_default=NOW)
    ended_at: Mapped[datetime | None] = mapped_column(Ts)
    usd: Mapped[Decimal | None] = mapped_column(Usd)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class EvalTaskRow(Base):
    __tablename__ = "eval_tasks"

    id: Mapped[UUID] = _pk()
    suite: Mapped[str] = mapped_column(Text)
    version: Mapped[str] = mapped_column(Text)
    source_ref: Mapped[str] = mapped_column(Text)
    inputs: Mapped[dict[str, Any]] = mapped_column(JSONB)
    oracle_ref: Mapped[str] = mapped_column(Text)


class EvalResultRow(Base):
    __tablename__ = "eval_results"

    experiment_id: Mapped[UUID] = mapped_column(primary_key=True)
    task_id: Mapped[UUID] = mapped_column(primary_key=True)
    attempt: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    outcome: Mapped[dict[str, Any]] = mapped_column(JSONB)
    usd: Mapped[Decimal] = mapped_column(Usd, server_default=ZERO)
    trace_id: Mapped[str] = mapped_column(CHAR(32))
    run_id: Mapped[UUID | None]


class GroundingCheckRow(Base):
    __tablename__ = "grounding_checks"

    id: Mapped[UUID] = _pk()
    run_id: Mapped[UUID | None]
    output_ref: Mapped[str] = mapped_column(Text)
    check_type: Mapped[str] = mapped_column(Text)
    passed: Mapped[bool] = mapped_column(Boolean)
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))
    attempt: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    created_at: Mapped[datetime] = _created()


class ControlActionRow(Base):
    __tablename__ = "control_actions"

    id: Mapped[UUID] = _pk()
    kind: Mapped[str] = mapped_column(Text)
    subject: Mapped[str] = mapped_column(Text)
    client: Mapped[str] = mapped_column(Text)
    owner_identity: Mapped[str] = mapped_column(Text)
    at: Mapped[datetime] = mapped_column(Ts, server_default=NOW)
    outcome: Mapped[str] = mapped_column(Text)
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))


class ControlStateRow(Base):
    __tablename__ = "control_state"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONB)
    changed_by_action: Mapped[UUID | None]
    changed_at: Mapped[datetime] = mapped_column(Ts, server_default=NOW)


ALL_ROWS = (
    EventRow, JobRow, ApprovalRow, RunRow, RunStageRow, LlmCallRow, BudgetConfigRow,
    BudgetCycleRow, BudgetLineRow, BudgetReservationRow, BudgetCapRaiseRow, ProviderBlockRow,
    UsageReconciliationRow, NotificationRow, PromptVersionRow, RunTokenRow, ConfigSnapshotRow,
    ExperimentRow, EvalTaskRow, EvalResultRow, GroundingCheckRow, ControlActionRow,
    ControlStateRow,
)  # fmt: skip
