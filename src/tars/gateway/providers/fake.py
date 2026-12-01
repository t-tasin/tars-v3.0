"""A scripted provider for tests: no network, no model, no SDK."""

from __future__ import annotations

from tars.gateway.config import Usage
from tars.gateway.errors import ProviderError
from tars.gateway.providers.base import ProviderRequest, ProviderResult


class FakeProvider:
    """Returns scripted results in order and records the requests it was given.

    A scripted `Exception` is raised instead of returned. `token_count` is what
    `count_tokens` returns, or raises when it is an exception; `count_calls` counts the calls.
    """

    def __init__(
        self, script: list[ProviderResult | Exception], token_count: int | Exception | None = None
    ) -> None:
        self.script = script
        self.token_count = token_count
        self.requests: list[ProviderRequest] = []
        self.count_calls = 0

    async def complete(self, req: ProviderRequest) -> ProviderResult:
        self.requests.append(req)
        if not self.script:
            raise ProviderError(retryable=False)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def embed(self, model: str, texts: list[str]) -> tuple[list[list[float]], Usage, int]:
        return (
            [[float(len(t)), 1.0] for t in texts],
            Usage(input_tokens=len(texts), output_tokens=0),
            1,
        )

    async def count_tokens(self, req: ProviderRequest) -> int:
        self.count_calls += 1
        if isinstance(self.token_count, Exception):
            raise self.token_count
        if self.token_count is None:
            raise ProviderError(retryable=False)
        return self.token_count
