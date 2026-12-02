"""The gateway's HTTP face: `POST /v1/calls`, `/v1/embeddings`, `/v1/prompts` and `GET /healthz`.

Every route but `/healthz` needs `Authorization: Bearer <token>`; only the SHA-256 of a
token is kept. Every failure is the body `{"error": {"code": str, "detail": dict}}` with the
status the error type maps to. Details carry identifiers and amounts, never text from a
prompt or completion, and an unexpected failure is an opaque 500.
"""

from __future__ import annotations

import gc
import hashlib
import hmac
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from tars.core.errors import describe_error
from tars.core.logging import get_logger
from tars.gateway import errors as gerr
from tars.gateway.policy import ServicePolicy, check_tokens_have_policies
from tars.gateway.schemas import EmbedRequest, GatewayRequest, PromptRequest, PromptResponse
from tars.gateway.service import Gateway

log = get_logger(__name__)

MAX_BODY_BYTES = 8 * 1024 * 1024
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


_TYPED = (
    gerr.GatewayError,
    gerr.BudgetExhausted,
    gerr.HardStopReached,
    gerr.NoCurrentCycle,
    gerr.RunIdRequired,
)


def _error_response(exc: BaseException) -> JSONResponse:
    if not isinstance(exc, _TYPED):
        log.error("gateway.unexpected_failure", error=describe_error(exc))
        exc = gerr.GatewayInternalError()
    status, body = gerr.error_body(exc)
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse(body, status_code=status, headers=headers)


async def _read[M: BaseModel](request: Request, model: type[M]) -> M:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise gerr.InvalidRequest("body_too_large")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_BODY_BYTES:
            raise gerr.InvalidRequest("body_too_large")
        chunks.append(chunk)
    try:
        return model.model_validate_json(b"".join(chunks))
    except ValidationError:
        # pydantic's message quotes the input; say only that the body is not acceptable
        raise gerr.InvalidRequest("body") from None


def _freeze_long_lived_objects() -> None:
    """Move every object alive when the service starts (modules, configuration, the gateway
    and its wiring, all kept for the life of the process) out of the cyclic collector's
    generations, after one collection so that no garbage is kept with them. A full
    collection, which can run inside any request, then walks only what was made since, not
    the whole of the process; the collector itself stays on throughout.

    Only the first start in a process freezes. At a later one (a second application, or the
    same one started again, as tests do) the objects alive include whatever earlier work
    left, such as an earlier application and its gateway: frozen, they would never be
    collected."""
    global _frozen
    if _frozen:
        return
    _frozen = True
    gc.collect()
    gc.freeze()


_frozen = False


def create_app(
    gateway: Gateway,
    service_tokens: Mapping[str, str],
    policies: Mapping[str, ServicePolicy],
) -> FastAPI:
    """`service_tokens` maps a service name to the SHA-256 (hex) of its bearer token, and
    `policies` says what each service may do; a token whose service has no policy is refused
    here, at construction."""
    if not all(isinstance(d, str) and _DIGEST.fullmatch(d) for d in service_tokens.values()):
        raise gerr.GatewayConfigError("service tokens must be stored as lowercase SHA-256 hex")
    try:
        check_tokens_have_policies(service_tokens, policies)
    except Exception as exc:
        raise gerr.GatewayConfigError(str(exc)) from None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        _freeze_long_lived_objects()
        yield

    app = FastAPI(
        title="tars gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )

    def authenticate(request: Request) -> ServicePolicy:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise gerr.Unauthenticated
        presented = hashlib.sha256(token.encode("utf-8")).hexdigest()
        # compare against every token, with no early exit
        matches = [
            name
            for name, digest in service_tokens.items()
            if hmac.compare_digest(presented, digest)
        ]
        if len(matches) != 1:
            raise gerr.Unauthenticated
        return policies[matches[0]]

    async def serve(
        request: Request, handler: Callable[[ServicePolicy], Awaitable[dict[str, Any]]]
    ) -> JSONResponse:
        try:
            return JSONResponse(await handler(authenticate(request)))
        except Exception as exc:
            return _error_response(exc)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/calls")
    async def calls(request: Request) -> JSONResponse:
        async def run(policy: ServicePolicy) -> dict[str, Any]:
            req = await _read(request, GatewayRequest)
            if (
                not policy.permits_purpose(req.purpose)
                or req.alias not in policy.aliases
                or (req.allow_upper_tier and not policy.allow_upper_tier)
            ):
                raise gerr.Forbidden
            return (await gateway.call(req, service=policy.name)).model_dump(mode="json")

        return await serve(request, run)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> JSONResponse:
        async def run(policy: ServicePolicy) -> dict[str, Any]:
            req = await _read(request, EmbedRequest)
            if not policy.permits_purpose(req.purpose) or req.alias not in policy.aliases:
                raise gerr.Forbidden
            return (await gateway.embed(req, service=policy.name)).model_dump(mode="json")

        return await serve(request, run)

    @app.post("/v1/prompts")
    async def prompts(request: Request) -> JSONResponse:
        async def run(policy: ServicePolicy) -> dict[str, Any]:
            req = await _read(request, PromptRequest)
            if not policy.may_register_prompts or not policy.permits_purpose(req.purpose):
                raise gerr.Forbidden
            digest = await gateway.register_prompt(req.purpose, req.text)
            return PromptResponse(hash=digest).model_dump(mode="json")

        return await serve(request, run)

    return app
