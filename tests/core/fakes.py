"""Test doubles for the executor interface."""

from __future__ import annotations

from collections.abc import Callable

from tars.core.jobspec import JobResult, JobSpec


class FakeExecutor:
    """Returns a canned result, or whatever a factory builds from the job (it may raise)."""

    def __init__(self, result: JobResult | Callable[[JobSpec], JobResult]) -> None:
        self._result = result
        self.calls: list[JobSpec] = []

    async def execute_job(self, job: JobSpec) -> JobResult:
        self.calls.append(job)
        return self._result(job) if callable(self._result) else self._result
