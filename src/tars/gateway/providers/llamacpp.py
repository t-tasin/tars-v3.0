"""The local provider: a llama.cpp server reached over HTTP on this machine or the tailnet."""

from __future__ import annotations

import ipaddress
import math
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

from tars.gateway.config import InvalidUsage, Usage
from tars.gateway.errors import GatewayConfigError, ProviderError
from tars.gateway.providers.base import ProviderRequest, ProviderResult

# Where a local model may live: an IP literal on loopback, a private range, the tailnet's
# shared address space (100.64.0.0/10) or the IPv6 unique-local range, or the name
# `localhost`. Every other host name is refused without being looked up, and so is a public
# address.
_ALLOWED_NETWORKS = tuple(
    ipaddress.ip_network(n)
    for n in (
        "127.0.0.0/8",
        "::1/128",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
        "fc00::/7",
    )
)
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=5.0)


def _host_allowed(host: str) -> bool:
    host = host.lower()
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in network for network in _ALLOWED_NETWORKS)


def check_local_url(url: str) -> str:
    """The URL without a trailing slash, or `GatewayConfigError` unless it is a plain
    http(s) address on loopback, a private range or the tailnet."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        raise GatewayConfigError("the local model URL is malformed") from None
    if parts.scheme not in ("http", "https") or host is None:
        raise GatewayConfigError("the local model URL must be http or https with a host")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise GatewayConfigError("the local model URL may not carry credentials, query or fragment")
    if not _host_allowed(host):
        raise GatewayConfigError(
            "the local model URL must be loopback, private or tailnet IP, or localhost"
        )
    return url.rstrip("/")


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _usage(payload: Mapping[str, Any], completion_key: str | None) -> Usage:
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        raise ProviderError(retryable=False)
    prompt = usage.get("prompt_tokens")
    completion = usage.get(completion_key) if completion_key else 0
    if not _is_count(prompt) or not _is_count(completion):
        raise ProviderError(retryable=False)
    try:
        return Usage(input_tokens=prompt, output_tokens=completion)
    except InvalidUsage:
        raise ProviderError(retryable=False) from None


def _speed(payload: Mapping[str, Any]) -> float | None:
    """Generation speed from `timings.predicted_per_second`; unknown when absent or odd."""
    timings = payload.get("timings")
    value = timings.get("predicted_per_second") if isinstance(timings, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def parse_chat(
    payload: Mapping[str, Any], *, latency_ms: int = 0, model: str = ""
) -> ProviderResult:
    """A chat completion response as a result. Reads `choices[0].message.content` and ignores
    `reasoning_content`. Missing or malformed usage is a `ProviderError`; missing speed is None."""
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ProviderError(retryable=False) from None
    if not isinstance(content, str):
        raise ProviderError(retryable=False)
    reported = payload.get("model")
    return ProviderResult(
        text=content,
        usage=_usage(payload, "completion_tokens"),
        latency_ms=latency_ms,
        ttft_ms=None,
        tokens_per_second=_speed(payload),
        model=reported if isinstance(reported, str) else model,
    )


def parse_embeddings(payload: Mapping[str, Any], expected: int) -> tuple[list[list[float]], Usage]:
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected:
        raise ProviderError(retryable=False)
    ordered: dict[int, list[float]] = {}
    for position, item in enumerate(data):
        vector = item.get("embedding") if isinstance(item, Mapping) else None
        index = item.get("index", position) if isinstance(item, Mapping) else None
        if not _is_count(index) or not isinstance(vector, list) or not vector:
            raise ProviderError(retryable=False)
        if any(isinstance(x, bool) or not isinstance(x, int | float) for x in vector):
            raise ProviderError(retryable=False)
        floats = [float(x) for x in vector]
        if not all(math.isfinite(x) for x in floats):
            raise ProviderError(retryable=False)
        ordered[index] = floats
    if sorted(ordered) != list(range(expected)) or len({len(v) for v in ordered.values()}) != 1:
        raise ProviderError(retryable=False)
    return [ordered[i] for i in range(expected)], _usage(payload, None)


class LlamaCppProvider:
    """Talks to one llama.cpp server. Every request is sent with explicit timeouts and
    without following redirects, to the one address checked at construction."""

    def __init__(
        self,
        base_url: str,
        http: httpx.AsyncClient,
        *,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._base = check_local_url(base_url)
        if http.trust_env:
            # proxy settings and certificate paths from the environment could redirect a call
            raise GatewayConfigError("the local model's HTTP client must not read the environment")
        self._http = http
        self._timeout = timeout
        self._timer = timer

    @classmethod
    def connect(
        cls, base_url: str, *, timeout: httpx.Timeout = DEFAULT_TIMEOUT
    ) -> LlamaCppProvider:
        """A provider with its own client, which ignores proxy settings in the environment."""
        client = httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False)
        return cls(base_url, client, timeout=timeout)

    async def _post(self, path: str, body: dict[str, Any]) -> tuple[Mapping[str, Any], int]:
        started = self._timer()
        try:
            response = await self._http.post(
                self._base + path, json=body, timeout=self._timeout, follow_redirects=False
            )
        except httpx.HTTPError:
            raise ProviderError(retryable=True) from None
        latency_ms = max(0, round((self._timer() - started) * 1000))
        if response.status_code != 200:
            raise ProviderError(retryable=response.status_code in _RETRYABLE_STATUS)
        try:
            payload = response.json()
        except ValueError:
            raise ProviderError(retryable=False) from None
        if not isinstance(payload, Mapping):
            raise ProviderError(retryable=False)
        return payload, latency_ms

    async def complete(self, req: ProviderRequest) -> ProviderResult:
        messages = [{"role": "system", "content": req.system}] if req.system else []
        body: dict[str, Any] = {
            **req.params,
            "model": req.model,
            "messages": [*messages, *req.messages],
            "max_tokens": req.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if req.output_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "strict": True, "schema": req.output_schema},
            }
        payload, latency_ms = await self._post("/v1/chat/completions", body)
        return parse_chat(payload, latency_ms=latency_ms, model=req.model)

    async def embed(self, model: str, texts: list[str]) -> tuple[list[list[float]], Usage, int]:
        payload, latency_ms = await self._post("/v1/embeddings", {"model": model, "input": texts})
        vectors, usage = parse_embeddings(payload, len(texts))
        return vectors, usage, latency_ms

    async def count_tokens(self, req: ProviderRequest) -> int:
        """Local models have no price tier, so the gateway never asks."""
        raise ProviderError(retryable=False)
