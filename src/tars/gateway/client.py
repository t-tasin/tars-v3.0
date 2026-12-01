"""A client for the gateway's HTTP API that raises the same typed errors the service does."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from tars.gateway import errors as gerr
from tars.gateway.schemas import (
    EmbedRequest,
    EmbedResponse,
    GatewayRequest,
    GatewayResponse,
    PromptRequest,
    PromptResponse,
)

DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0)


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        http: httpx.AsyncClient | None = None,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._timeout = timeout
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def _post(self, path: str, body: BaseModel) -> Any:
        try:
            response = await self._http.post(
                self._base + path,
                json=body.model_dump(mode="json"),
                headers=self._headers,
                timeout=self._timeout,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            raise gerr.GatewayUnavailable from None
        try:
            payload = response.json()
        except ValueError:
            raise gerr.GatewayUnavailable from None
        if response.status_code == 200:
            return payload
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict) or not isinstance(error.get("code"), str):
            raise gerr.GatewayUnavailable
        detail = error.get("detail")
        raise gerr.error_from_body(error["code"], detail if isinstance(detail, dict) else {})

    async def call(self, req: GatewayRequest) -> GatewayResponse:
        payload = await self._post("/v1/calls", req)
        try:
            return GatewayResponse.model_validate(payload)
        except ValidationError:
            raise gerr.GatewayUnavailable from None

    async def embed(self, req: EmbedRequest) -> EmbedResponse:
        payload = await self._post("/v1/embeddings", req)
        try:
            return EmbedResponse.model_validate(payload)
        except ValidationError:
            raise gerr.GatewayUnavailable from None

    async def register_prompt(self, purpose: str, text: str) -> str:
        payload = await self._post("/v1/prompts", PromptRequest(purpose=purpose, text=text))
        try:
            return PromptResponse.model_validate(payload).hash
        except ValidationError:
            raise gerr.GatewayUnavailable from None
