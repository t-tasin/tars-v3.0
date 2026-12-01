"""What a call may cost before it is made, and what it did cost after: the size-tier
decision, the worst-case bound, the check of reported usage and the exact cost."""

from __future__ import annotations

import asyncio
from decimal import Decimal

from tars.core.errors import describe_error
from tars.gateway import errors as gerr
from tars.gateway.config import InvalidUsage, PriceTable, PriceTableError, Tier, Usage
from tars.gateway.context import CallContext
from tars.gateway.providers.base import ProviderRequest, ProviderResult, input_byte_bound


class BadResult(Exception):
    """The provider replied, but with something the gateway will not trust."""


class CostFailed(Exception):
    """The exact cost could not be computed from the reported usage."""


class Pricer:
    def __init__(self, prices: PriceTable) -> None:
        self.prices = prices

    async def worst_case(self, c: CallContext, preq: ProviderRequest) -> Decimal:
        """The most this request can cost, at the size tier it can be billed at."""
        model = c.target.model
        threshold = self.prices.models[model].tier_threshold_tokens
        bound = input_byte_bound(preq)
        tier: Tier = "base"
        counted: int | None = None
        # A token is at least one byte: a request within `threshold` bytes is within it in
        # tokens. Only a larger one needs the provider's own count to decide.
        if threshold is not None and bound > threshold:
            try:
                counted = await c.provider.count_tokens(preq)
                if isinstance(counted, bool) or not isinstance(counted, int) or counted < 0:
                    raise BadResult
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise gerr.TokenCountFailed(
                    model,
                    describe_error(exc),
                    retryable=isinstance(exc, gerr.GatewayError) and exc.retryable,
                ) from None
            if counted > threshold:
                if not c.allow_upper_tier:
                    raise gerr.UpperTierNotAllowed(model, counted, threshold)
                tier, counted = "upper", None  # priced on the byte bound, which is never lower
        rate = "max_input_side" if preq.cache_policy == "stable_prefix" else "input"
        try:
            return self.prices.worst_case(
                model,
                bound,
                preq.max_tokens,
                batch=False,
                input_rate=rate,
                tier=tier,
                counted_prompt_tokens=counted,
            )
        except PriceTableError:
            raise gerr.GatewayInternalError from None

    @staticmethod
    def trusted_usage(result: ProviderResult) -> Usage:
        """The reported usage, rebuilt through `Usage` so that anything but exact, non-negative
        integers is refused."""
        try:
            u = result.usage
            return Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_write_5m_tokens=u.cache_write_5m_tokens,
                cache_write_1h_tokens=u.cache_write_1h_tokens,
                cache_read_tokens=u.cache_read_tokens,
            )
        except (InvalidUsage, AttributeError, TypeError):
            raise BadResult from None

    def cost(self, c: CallContext, usage: Usage) -> tuple[Decimal, str]:
        if not c.target.paid:
            return Decimal(0), "base"
        try:
            return self.prices.cost(c.target.model, usage, batch=False)
        except (PriceTableError, ArithmeticError):
            raise CostFailed from None
