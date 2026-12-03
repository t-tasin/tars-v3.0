"""Needs the real Admin key on the host: reads the live cost report. Run with --run-host."""

import os
from datetime import date, timedelta

import httpx
import pytest
from pydantic import SecretStr

from tars.creditmon.usage_source import AnthropicAnalyticsSource

pytestmark = pytest.mark.host


@pytest.fixture
async def live_source():
    key = os.environ.get("TARS_ANTHROPIC_ADMIN_KEY")
    if not key:
        pytest.skip("TARS_ANTHROPIC_ADMIN_KEY is not set")
    async with httpx.AsyncClient(timeout=30) as http:
        yield AnthropicAnalyticsSource(SecretStr(key), http)


async def test_live_cost_report_parses(live_source):  # needs the Admin key
    report = await live_source.daily_costs(date.today() - timedelta(days=3), date.today())
    assert report.data_refreshed_at.tzinfo is not None
    assert all(r.usd >= 0 for r in report.rows)
