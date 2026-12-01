"""The shared contract for an executor job: what to run, and what came back."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

JobStatus = Literal["succeeded", "failed"]


class JobSpec(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    purpose: str
    prompt: str
    allowed_tools: list[str] = Field(default_factory=list)
    working_dir: str | None = None
    # Wall-clock bound on the whole run; None means unbounded.
    timeout_s: float | None = None
    # Opaque per-purpose metadata carried untouched from dispatch to a worker's finisher.
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: UUID | None = None
    budget_line: str | None = None
    reserved_usd: Decimal | None = None


class JobResult(BaseModel):
    job_id: UUID
    status: JobStatus
    output: str
    tokens_used: int | None = None
    actual_usd: Decimal | None = None
    # Class name of the failure (or a fixed word such as "abandoned"), never message text.
    error_type: str | None = None
    artifacts_path: str | None = None


class Executor(Protocol):
    """Anything that can run a job to completion."""

    async def execute_job(self, job: JobSpec) -> JobResult: ...
