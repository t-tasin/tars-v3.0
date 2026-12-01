"""What every model provider offers the gateway, and what the gateway sends one."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from tars.gateway.config import AliasTarget, Usage
from tars.gateway.errors import GatewayConfigError

# Alias parameters a provider may be given. Anything else in an alias (a base_url, headers, a
# request body, tools, a tool choice) could redirect a call or widen what it does, so it is
# refused when the gateway is built, not dropped.
ALLOWED_PARAMS: Mapping[str, frozenset[str]] = {
    "llamacpp": frozenset(
        {"temperature", "top_p", "top_k", "min_p", "seed", "stop", "repeat_penalty"}
    ),
    "fake": frozenset({"temperature", "top_p", "top_k", "seed", "stop"}),
    "anthropic": frozenset({"temperature", "top_p", "top_k", "stop_sequences"}),
}

# Bytes counted on top of the serialised request, because a tokenizer-side template adds role
# markers and separators that are not bytes of our JSON: a fixed amount per request and per
# message. Generous on purpose: the bound only has to be above the real token count.
FRAMING_BYTES = 4096
FRAMING_BYTES_PER_MESSAGE = 256


@dataclass(frozen=True)
class ProviderRequest:
    model: str
    system: str | None
    messages: list[dict[str, Any]]
    output_schema: dict[str, Any] | None
    max_tokens: int
    cache_policy: Literal["none", "stable_prefix"]
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderResult:
    text: str
    usage: Usage
    latency_ms: int
    ttft_ms: int | None
    tokens_per_second: float | None
    model: str


class Provider(Protocol):
    async def complete(self, req: ProviderRequest) -> ProviderResult: ...

    async def embed(self, model: str, texts: list[str]) -> tuple[list[list[float]], Usage, int]: ...

    async def count_tokens(self, req: ProviderRequest) -> int:
        """The exact prompt token count the provider will bill for this request, including
        the system prompt and tools. Used only for the size-tier decision."""
        ...


def input_byte_bound(req: ProviderRequest) -> int:
    """An upper bound, in bytes, on everything the request sends in.

    It counts the UTF-8 length of the model name, the system prompt, every message (role and
    content), the output schema and the forwarded parameters, all serialised as JSON (which
    is never shorter than the raw text), plus `FRAMING_BYTES` and `FRAMING_BYTES_PER_MESSAGE`
    for each message (and the system prompt) for the framing a provider adds. A token is at
    least one byte, so the token count of the request can not exceed this number.
    """
    body = {
        "model": req.model,
        "system": req.system,
        "messages": req.messages,
        "schema": req.output_schema,
        "params": dict(req.params),
    }
    serialised = json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str)
    parts = len(req.messages) + (1 if req.system else 0)
    return len(serialised.encode("utf-8")) + FRAMING_BYTES + FRAMING_BYTES_PER_MESSAGE * parts


def provider_key(target: AliasTarget) -> str:
    """The key under which the gateway looks up the provider for an alias: the provider name,
    and for an alias with its own base URL, `name@base_url`."""
    return target.provider if target.base_url is None else f"{target.provider}@{target.base_url}"


def plain(value: Any) -> Any:
    """Plain, JSON-serialisable data from a deeply frozen alias value."""
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _value_ok(name: str, value: Any) -> bool:
    if name in ("stop", "stop_sequences"):
        if isinstance(value, list):
            return all(isinstance(v, str) for v in value)
        return isinstance(value, str)
    return _is_number(value)


def allowed_params(target: AliasTarget) -> dict[str, Any]:
    """The alias parameters as plain data, or `GatewayConfigError` for any name not on the
    provider's allow-list or any value of the wrong kind."""
    allowed = ALLOWED_PARAMS.get(target.provider, frozenset())
    out: dict[str, Any] = {}
    for name, value in target.params.items():
        if name not in allowed:
            raise GatewayConfigError(f"alias {target.alias!r}: parameter {name!r} is not allowed")
        value = plain(value)
        if not _value_ok(name, value):
            raise GatewayConfigError(f"alias {target.alias!r}: parameter {name!r} has a bad value")
        out[name] = value
    return out
