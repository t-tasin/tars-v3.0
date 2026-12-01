"""The provider's cost report, as daily dollar figures.

This is the only code that knows the shape of the provider's reporting API. It reads
`GET /v1/organizations/analytics/cost` with raw HTTP (no provider SDK), grouped by
workspace and model in daily buckets.

Read from the provider's public documentation (the "Usage and Cost Analytics API" page and
the cost endpoint reference on platform.claude.com):

- authentication with an Admin key in `x-api-key`; the beta header
  `anthropic-beta: analytics-usage-cost-2026-08-24` and an `anthropic-version` header;
- query: `starting_at`, `ending_at` (RFC 3339, at most 31 days apart), `time_bucket_width=1d`,
  `group_by[]=workspace_id`, `group_by[]=model`, `limit` (rows per page, 1 to 1,000), `page`;
- response: `data` (rows with `starting_at`, `ending_at`, `group.workspace_id`, `group.model`
  and `cost.amount`), `has_more`, `next_page`, `data_refreshed_at` (null when no data covers
  the range);
- `cost.amount` is a decimal string in cents with six decimal places;
- an expired page cursor answers HTTP 410: start again from the first page.

Every name that comes from that documentation is gathered in the constants below, so a
correction is made in one place. The one assumption not stated there: a row with a null
model (a cost that belongs to no model) or a null workspace is kept under the placeholder
names below rather than dropped, so its money still counts.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import unicodedata
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

from tars.core.logging import get_logger
from tars.core.yamlio import EXACT_CONTEXT, to_money

log = get_logger(__name__)

BETA_HEADER = "analytics-usage-cost-2026-08-24"
API_VERSION = "2026-10-21"
COST_PATH = "/v1/organizations/analytics/cost"
BUCKET_WIDTH = "1d"
GROUP_BY = ("workspace_id", "model")
PAGE_SIZE = 1000
MAX_PAGES = 20
MAX_RANGE_DAYS = 31
# An identifier from the report (a workspace or model name) longer than this, or holding a
# control, format or line-separator character, is replaced by a placeholder and a short hash.
MAX_IDENTIFIER = 100
NO_MODEL = "(no model)"
NO_WORKSPACE = "(no workspace)"
# What `data_refreshed_at` becomes when the provider has refreshed nothing for the range:
# older than any day, so no day can look settled on it.
NEVER_REFRESHED = datetime(1970, 1, 1, tzinfo=UTC)

# This process may use a tenth of the organisation's 60 requests a minute.
REQUESTS_PER_MINUTE = 6
MAX_RETRIES = 3
_BACKOFF_BASE_SECONDS = 1.0
_MAX_WAIT_SECONDS = 120.0


class UsageSourceError(Exception):
    """The provider's report could not be read or did not have the expected shape."""


@dataclass(frozen=True)
class ProviderDailyCost:
    day: date
    workspace_id: str
    model: str
    usd: Decimal


@dataclass(frozen=True)
class ProviderCostReport:
    """`rows` hold only non-negative amounts, one per (day, workspace, model). A negative line
    (a credit or an adjustment) is never added into a row, so it can never lower a figure;
    it is listed in `negative_lines` with its own amount instead."""

    rows: list[ProviderDailyCost]
    data_refreshed_at: datetime
    negative_lines: list[ProviderDailyCost] = field(default_factory=list)


class UsageSource(Protocol):
    async def daily_costs(self, start: date, end_exclusive: date) -> ProviderCostReport: ...


def clean_identifier(value: str) -> str:
    """The identifier itself when it is plain text of a sane length; otherwise a fixed
    placeholder with a short hash of the original, so that distinct hostile values stay
    distinct and nothing hostile is stored, logged or put in an alert. The one place where
    text from the report is made safe; applying it twice changes nothing."""
    if len(value) <= MAX_IDENTIFIER and not any(
        unicodedata.category(c).startswith("C") or unicodedata.category(c) in ("Zl", "Zp")
        for c in value
    ):
        return value
    digest = hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:10]
    return f"(unusable id {digest})"


def parse_cents(value: str) -> Decimal:
    """Dollars from the provider's amount: a decimal string in cents, exactly."""
    if not isinstance(value, str):
        raise ValueError("a cost amount must be a decimal string")
    try:
        cents = to_money(value)
    except (TypeError, ValueError):
        raise ValueError("a cost amount must be a plain decimal string") from None
    with localcontext(EXACT_CONTEXT):
        return cents.scaleb(-2)


class _Limiter:
    """At most `limit` requests in any sliding `window` seconds."""

    def __init__(
        self,
        limit: int,
        window: float,
        clock: Callable[[], float],
        sleep: Callable[[float], Awaitable[None]],
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._sleep = sleep
        self._starts: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = self._clock()
                while self._starts and self._starts[0] <= now - self._window:
                    self._starts.popleft()
                if len(self._starts) < self._limit:
                    self._starts.append(now)
                    return
                await self._sleep(self._starts[0] + self._window - now)


def _utc_stamp(day: date) -> str:
    return datetime(day.year, day.month, day.day, tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(value: object, what: str) -> datetime:
    if not isinstance(value, str):
        raise UsageSourceError(f"{what} is not a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise UsageSourceError(f"{what} is not a timestamp") from None
    if parsed.tzinfo is None:
        raise UsageSourceError(f"{what} has no time zone")
    return parsed.astimezone(UTC)


class AnthropicAnalyticsSource:
    def __init__(
        self,
        admin_key: SecretStr,
        http: httpx.AsyncClient,
        base_url: str = "https://api.anthropic.com",
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._key = admin_key
        self._http = http
        self._base = base_url.rstrip("/")
        self._sleep = sleep
        self._limiter = _Limiter(REQUESTS_PER_MINUTE, 60.0, clock, sleep)

    async def daily_costs(self, start: date, end_exclusive: date) -> ProviderCostReport:
        days = (end_exclusive - start).days
        if days < 1 or days > MAX_RANGE_DAYS:
            raise ValueError(f"the range must be 1 to {MAX_RANGE_DAYS} whole days")
        for restart in (True, False):  # a second expired cursor is an error
            try:
                return await self._read_all(start, end_exclusive)
            except _CursorExpired:
                if not restart:
                    raise UsageSourceError("the provider's page cursor expired twice") from None
                log.info("reconcile.cursor_expired_restart")
        raise AssertionError("unreachable")  # pragma: no cover

    async def _read_all(self, start: date, end_exclusive: date) -> ProviderCostReport:
        totals: dict[tuple[date, str, str], Decimal] = {}
        negatives: list[ProviderDailyCost] = []
        refreshed: datetime | None = None
        page: str | None = None
        first = True
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            body = await self._get_page(start, end_exclusive, page)
            data = body.get("data")
            if not isinstance(data, list):
                raise UsageSourceError("the report has no data list")
            if first:
                raw = body.get("data_refreshed_at")
                refreshed = None if raw is None else _parse_time(raw, "data_refreshed_at")
                first = False
            for item in data:
                key, usd = _parse_row(item)
                if usd < 0:
                    negatives.append(ProviderDailyCost(*key, usd))
                else:
                    totals[key] = totals.get(key, Decimal(0)) + usd
            has_more = body.get("has_more")
            page = body.get("next_page")
            if not has_more:
                break
            if not isinstance(page, str) or not page:
                raise UsageSourceError("the report says there is more but gives no cursor")
            if page in seen:
                raise UsageSourceError("the report repeated a page cursor")
            seen.add(page)
        else:
            raise UsageSourceError(f"the report needs more than {MAX_PAGES} pages")
        rows = [
            ProviderDailyCost(day, workspace, model, usd)
            for (day, workspace, model), usd in sorted(totals.items())
        ]
        return ProviderCostReport(
            rows, refreshed if refreshed is not None else NEVER_REFRESHED, negatives
        )

    async def _get_page(self, start: date, end_exclusive: date, page: str | None) -> dict[str, Any]:
        params: list[tuple[str, str]] = [
            ("starting_at", _utc_stamp(start)),
            ("ending_at", _utc_stamp(end_exclusive)),
            ("time_bucket_width", BUCKET_WIDTH),
            *[("group_by[]", g) for g in GROUP_BY],
            ("limit", str(PAGE_SIZE)),
        ]
        if page is not None:
            params.append(("page", page))
        headers = {
            "x-api-key": self._key.get_secret_value(),
            "anthropic-version": API_VERSION,
            "anthropic-beta": BETA_HEADER,
        }
        for attempt in range(MAX_RETRIES + 1):
            await self._limiter.acquire()
            wait = min(_BACKOFF_BASE_SECONDS * 2**attempt, _MAX_WAIT_SECONDS)
            try:
                response = await self._http.get(
                    self._base + COST_PATH, params=params, headers=headers
                )
            except httpx.TransportError as exc:
                failure = type(exc).__name__
            else:
                status = response.status_code
                if status == 200:
                    return _json_object(response)
                if status == 410 and page is not None:
                    raise _CursorExpired
                if status != 429 and status < 500:
                    raise UsageSourceError(f"the provider refused the request (HTTP {status})")
                failure = f"HTTP {status}"
                retry_after = _retry_after(response)
                if retry_after is not None:
                    wait = min(max(wait, retry_after), _MAX_WAIT_SECONDS)
            if attempt == MAX_RETRIES:
                raise UsageSourceError(f"the provider's report is unavailable ({failure})")
            log.warning("reconcile.provider_retry", attempt=attempt + 1, failure=failure)
            await self._sleep(wait)
        raise AssertionError("unreachable")  # pragma: no cover


class _CursorExpired(Exception):
    pass


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        raise UsageSourceError("the report is not JSON") from None
    if not isinstance(body, dict):
        raise UsageSourceError("the report is not a JSON object")
    return body


def _parse_row(item: object) -> tuple[tuple[date, str, str], Decimal]:
    if not isinstance(item, dict):
        raise UsageSourceError("a report row is not an object")
    begins = _parse_time(item.get("starting_at"), "starting_at")
    ends = _parse_time(item.get("ending_at"), "ending_at")
    midnight = begins.hour == begins.minute == begins.second == begins.microsecond == 0
    if not midnight or ends - begins != timedelta(days=1):
        raise UsageSourceError("a report row is not one whole UTC day")
    group = item.get("group")
    cost = item.get("cost")
    if not isinstance(group, dict) or not isinstance(cost, dict):
        raise UsageSourceError("a report row has no group or cost")
    try:
        usd = parse_cents(cost.get("amount"))  # type: ignore[arg-type]
    except ValueError:
        raise UsageSourceError("a report row has an amount that is not a decimal string") from None
    model = group.get("model") or NO_MODEL
    workspace = group.get("workspace_id") or NO_WORKSPACE
    if not isinstance(model, str) or not isinstance(workspace, str):
        raise UsageSourceError("a report row has a model or workspace that is not text")
    return (begins.date(), clean_identifier(workspace), clean_identifier(model)), usd
