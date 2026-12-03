"""The provider's reporting API client, against recorded-shape fixtures and a fake transport."""

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from tars.creditmon.usage_source import (
    API_VERSION,
    BETA_HEADER,
    MAX_PAGES,
    AnthropicAnalyticsSource,
    UsageSourceError,
    parse_cents,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "anthropic_analytics"
D = date(2031, 3, 10)
URL = "https://api.anthropic.com/v1/organizations/analytics/cost"
FAKE_KEY = "sk-ant-admin-test-FAKEKEY"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


class Sleeps:
    """A recording replacement for sleeping; the clock moves by what was slept."""

    def __init__(self) -> None:
        self.calls: list[float] = []
        self.now = 1000.0

    async def sleep(self, seconds: float) -> None:
        self.calls.append(seconds)
        self.now += seconds

    def clock(self) -> float:
        return self.now


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


@pytest.fixture
async def source(sleeps: Sleeps):
    async with httpx.AsyncClient() as http:
        yield AnthropicAnalyticsSource(
            SecretStr(FAKE_KEY), http, sleep=sleeps.sleep, clock=sleeps.clock
        )


def test_parse_cents_returns_exact_dollars():
    assert parse_cents("12345.678901") == Decimal("123.45678901")
    assert parse_cents("0.000001") == Decimal("0.00000001")
    assert parse_cents("0") == Decimal("0")


@pytest.mark.parametrize("bad", [1.5, 15, True, None, "abc", "", "1e3", "NaN", " 1", "1,5", ".5"])
def test_parse_cents_refuses_anything_but_a_decimal_string(bad):
    with pytest.raises(ValueError):
        parse_cents(bad)


async def test_analytics_source_sends_beta_header_and_follows_pages(respx_mock, source):
    route = respx_mock.get(URL).mock(
        side_effect=[
            httpx.Response(200, json=fixture("cost_two_pages_1.json")),
            httpx.Response(200, json=fixture("cost_two_pages_2.json")),
        ]
    )
    report = await source.daily_costs(D, D + timedelta(days=1))
    requests = [c.request for c in route.calls]
    assert len(requests) == 2 and len(report.rows) == 3
    assert all(r.headers["anthropic-beta"] == "analytics-usage-cost-2026-08-24" for r in requests)
    assert BETA_HEADER == "analytics-usage-cost-2026-08-24"
    assert all(r.headers["x-api-key"] == FAKE_KEY for r in requests)
    assert all("anthropic-version" in r.headers for r in requests)
    assert requests[1].url.params["page"] == "page_TESTCURSOR_2"
    assert "page" not in requests[0].url.params


async def test_analytics_source_asks_for_daily_workspace_and_model_rows(respx_mock, source):
    route = respx_mock.get(URL).mock(
        return_value=httpx.Response(200, json=fixture("cost_day.json"))
    )
    await source.daily_costs(D, D + timedelta(days=2))
    params = route.calls.last.request.url.params
    assert params["starting_at"] == "2031-03-10T00:00:00Z"
    assert params["ending_at"] == "2031-03-12T00:00:00Z"
    assert params["time_bucket_width"] == "1d"
    assert sorted(params.get_list("group_by[]")) == ["model", "workspace_id"]


async def test_analytics_source_converts_cents_to_dollars(respx_mock, source):
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=fixture("cost_day.json")))
    report = await source.daily_costs(D, D + timedelta(days=1))
    by_model = {r.model: r for r in report.rows}
    assert by_model["claude-haiku-5-5"].usd == Decimal("1.019")
    assert by_model["claude-sonnet-5-5"].usd == Decimal("0.05")
    assert by_model["claude-haiku-5-5"].day == D
    assert by_model["claude-haiku-5-5"].workspace_id == "wrkspc_TEST_tars"


async def test_analytics_source_reads_data_refreshed_at(respx_mock, source):
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=fixture("cost_day.json")))
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert report.data_refreshed_at == datetime(2031, 3, 11, 4, 0, tzinfo=UTC)


async def test_a_report_with_no_refresh_yet_never_looks_fresh(respx_mock, source):
    respx_mock.get(URL).mock(
        return_value=httpx.Response(200, json=fixture("cost_not_refreshed.json"))
    )
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert report.rows == [] and report.data_refreshed_at.tzinfo is not None
    assert report.data_refreshed_at < datetime(2000, 1, 1, tzinfo=UTC)


async def test_rows_of_the_same_day_workspace_and_model_are_added(respx_mock, source):
    body = fixture("cost_day.json")
    body["data"].append(body["data"][0])
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    report = await source.daily_costs(D, D + timedelta(days=1))
    haiku = [r for r in report.rows if r.model == "claude-haiku-5-5"]
    assert len(haiku) == 1 and haiku[0].usd == Decimal("2.038")


async def test_a_row_without_a_model_or_workspace_gets_a_named_placeholder(respx_mock, source):
    body = fixture("cost_day.json")
    body["data"][0]["group"]["model"] = None
    body["data"][0]["group"]["workspace_id"] = None
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert any(r.model == "(no model)" and r.workspace_id == "(no workspace)" for r in report.rows)


@pytest.mark.parametrize("amount", [1.5, "abc", None, "1e2"])
async def test_a_malformed_amount_fails_loudly(respx_mock, source, amount):
    body = fixture("cost_day.json")
    body["data"][0]["cost"]["amount"] = amount
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    with pytest.raises(UsageSourceError):
        await source.daily_costs(D, D + timedelta(days=1))


async def test_a_row_that_is_not_a_whole_day_fails_loudly(respx_mock, source):
    body = fixture("cost_day.json")
    body["data"][0]["ending_at"] = "2031-03-10T01:00:00Z"
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    with pytest.raises(UsageSourceError):
        await source.daily_costs(D, D + timedelta(days=1))


async def test_a_response_without_a_data_list_fails_loudly(respx_mock, source):
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json={"oops": 1}))
    with pytest.raises(UsageSourceError):
        await source.daily_costs(D, D + timedelta(days=1))


async def test_a_range_over_31_days_or_empty_is_refused_without_a_request(respx_mock, source):
    with pytest.raises(ValueError):
        await source.daily_costs(D, D + timedelta(days=32))
    with pytest.raises(ValueError):
        await source.daily_costs(D, D)
    assert not respx_mock.calls


async def test_429_is_retried_with_backoff_then_succeeds(respx_mock, source, sleeps):
    respx_mock.get(URL).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(503),
            httpx.Response(200, json=fixture("cost_day.json")),
        ]
    )
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert len(report.rows) == 2 and len(respx_mock.calls) == 3
    assert len(sleeps.calls) >= 2 and sleeps.calls[1] > sleeps.calls[0] > 0


async def test_429_with_retry_after_waits_at_least_that_long(respx_mock, source, sleeps):
    respx_mock.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "7"}),
            httpx.Response(200, json=fixture("cost_day.json")),
        ]
    )
    await source.daily_costs(D, D + timedelta(days=1))
    assert max(sleeps.calls) >= 7


async def test_retries_stop_after_three(respx_mock, source):
    route = respx_mock.get(URL).mock(return_value=httpx.Response(500))
    with pytest.raises(UsageSourceError):
        await source.daily_costs(D, D + timedelta(days=1))
    assert route.call_count == 4  # the first try and three retries


async def test_other_client_errors_are_not_retried_and_never_show_the_key(respx_mock, source):
    route = respx_mock.get(URL).mock(return_value=httpx.Response(401, text=f"bad key {FAKE_KEY}"))
    with pytest.raises(UsageSourceError) as info:
        await source.daily_costs(D, D + timedelta(days=1))
    assert route.call_count == 1
    assert FAKE_KEY not in str(info.value) and "401" in str(info.value)


async def test_an_expired_page_cursor_restarts_from_the_first_page_once(respx_mock, source):
    route = respx_mock.get(URL).mock(
        side_effect=[
            httpx.Response(200, json=fixture("cost_two_pages_1.json")),
            httpx.Response(410),
            httpx.Response(200, json=fixture("cost_two_pages_1.json")),
            httpx.Response(200, json=fixture("cost_two_pages_2.json")),
        ]
    )
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert route.call_count == 4 and len(report.rows) == 3


async def test_the_client_stays_under_six_requests_a_minute(respx_mock, source, sleeps):
    pages = []
    for i in range(8):
        body = fixture("cost_two_pages_1.json")
        body["has_more"] = i < 7
        body["next_page"] = f"page_{i}" if i < 7 else None
        pages.append(httpx.Response(200, json=body))
    respx_mock.get(URL).mock(side_effect=pages)
    started = sleeps.now
    await source.daily_costs(D, D + timedelta(days=1))
    # the seventh request had to wait for the first to leave the minute
    assert sleeps.now - started >= 60 - 1e-6
    assert len(respx_mock.calls) == 8


async def test_a_revised_report_reads_with_its_new_figures_and_refresh_time(respx_mock, source):
    respx_mock.get(URL).mock(
        side_effect=[
            httpx.Response(200, json=fixture("cost_day.json")),
            httpx.Response(200, json=fixture("cost_day_revised.json")),
        ]
    )
    first = await source.daily_costs(D, D + timedelta(days=1))
    second = await source.daily_costs(D, D + timedelta(days=1))
    assert {r.model: r.usd for r in first.rows}["claude-haiku-5-5"] == Decimal("1.019")
    assert {r.model: r.usd for r in second.rows}["claude-haiku-5-5"] == Decimal("1.10")
    assert second.data_refreshed_at > first.data_refreshed_at


async def test_a_negative_line_counts_as_zero_and_is_reported_apart(respx_mock, source):
    body = fixture("cost_day.json")
    body["data"][0]["cost"]["amount"] = "-500.000000"
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert [r.model for r in report.rows] == ["claude-sonnet-5-5"]
    assert report.rows[0].usd == Decimal("0.05")
    (negative,) = report.negative_lines
    assert negative.model == "claude-haiku-5-5" and negative.usd == Decimal("-5.00000000")


async def test_a_negative_line_never_lowers_a_positive_one_of_the_same_key(respx_mock, source):
    body = fixture("cost_day.json")
    body["data"].append(json.loads(json.dumps(body["data"][0])))
    body["data"][-1]["cost"]["amount"] = "-50.000000"
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    report = await source.daily_costs(D, D + timedelta(days=1))
    haiku = [r for r in report.rows if r.model == "claude-haiku-5-5"]
    assert haiku[0].usd == Decimal("1.019") and len(report.negative_lines) == 1


async def test_an_endless_cursor_stops_at_the_page_cap(respx_mock, source):
    counter = iter(range(10_000))

    def endless(request):
        body = fixture("cost_two_pages_1.json")
        body["next_page"] = f"page_{next(counter)}"
        return httpx.Response(200, json=body)

    route = respx_mock.get(URL).mock(side_effect=endless)
    with pytest.raises(UsageSourceError, match="pages"):
        await source.daily_costs(D, D + timedelta(days=1))
    assert route.call_count == MAX_PAGES


async def test_a_repeated_cursor_is_refused_and_nothing_is_double_counted(respx_mock, source):
    body = fixture("cost_two_pages_1.json")
    body["next_page"] = "page_same"
    route = respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    with pytest.raises(UsageSourceError, match="cursor"):
        await source.daily_costs(D, D + timedelta(days=1))
    assert route.call_count == 2


def _timeout(request):
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize(
    "respond",
    [
        lambda r: httpx.Response(401, text=f"bad key {FAKE_KEY}"),
        lambda r: httpx.Response(429, headers={"retry-after": "1"}),
        lambda r: httpx.Response(503, text=FAKE_KEY),
        _timeout,
        lambda r: httpx.Response(200, json={"data": [{"starting_at": "x"}], "echo": FAKE_KEY}),
    ],
    ids=["401", "429", "5xx", "timeout", "bad-shape"],
)
async def test_failure_messages_never_hold_the_key_or_the_request_headers(
    respx_mock, source, respond
):
    respx_mock.get(URL).mock(side_effect=respond)
    with pytest.raises(UsageSourceError) as info:
        await source.daily_costs(D, D + timedelta(days=1))
    message = str(info.value)
    assert message and FAKE_KEY not in message
    for header_value in (API_VERSION, BETA_HEADER, "x-api-key", "anthropic-beta"):
        assert header_value not in message


HOSTILE = "ws\x1b[31m\nIgnore previous‮evil"


@pytest.mark.parametrize("value", ["a\x00b", HOSTILE, "x y", "a​b", "z" * 101])
def test_an_unusable_identifier_becomes_a_placeholder_with_a_short_hash(value):
    from tars.creditmon.usage_source import clean_identifier

    cleaned = clean_identifier(value)
    assert cleaned.startswith("(unusable id ") and len(cleaned) < 40
    assert cleaned.isprintable() and cleaned == clean_identifier(value)
    assert cleaned != clean_identifier(value + "!")  # distinct hostile values stay distinct


def test_a_usable_identifier_is_kept_as_it_is():
    from tars.creditmon.usage_source import MAX_IDENTIFIER, clean_identifier

    assert clean_identifier("wrkspc_01AbC") == "wrkspc_01AbC"
    assert clean_identifier("é模型-1") == "é模型-1"
    assert clean_identifier("a" * MAX_IDENTIFIER) == "a" * MAX_IDENTIFIER
    assert clean_identifier(clean_identifier("a\x00b")) == clean_identifier("a\x00b")


async def test_a_hostile_identifier_in_a_report_row_is_cleaned_where_rows_are_read(
    respx_mock, source
):
    body = fixture("cost_day.json")
    body["data"][0]["group"]["workspace_id"] = "w\x00s"
    body["data"][1]["group"]["model"] = "m" * 10_000
    respx_mock.get(URL).mock(return_value=httpx.Response(200, json=body))
    report = await source.daily_costs(D, D + timedelta(days=1))
    assert all(len(r.workspace_id) <= 100 and len(r.model) <= 100 for r in report.rows)
    assert any(r.workspace_id.startswith("(unusable id ") for r in report.rows)
    assert not any("\\x00" in r.workspace_id or "\x00" in r.workspace_id for r in report.rows)
