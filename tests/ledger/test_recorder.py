import os
import time
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest

from tars.gateway.config import PriceTable, load_price_table
from tars.ledger.errors import CallIdConflict, InvalidAmount
from tars.ledger.recorder import LlmCallRecord, record_call
from tests.db.helpers import InsufficientPrivilege, execute

D = Decimal


def record(**overrides) -> LlmCallRecord:
    base = dict(
        run_id=uuid4(),
        purpose="core.smoke",
        provider="anthropic",
        model="m1",
        alias="fast",
        tokens_in=1000,
        tokens_out=200,
        cache_write=10,
        cache_write_1h=20,
        cache_read=30,
        batch=True,
        usd=D("0.0123"),
        price_version="2031-03",
        price_tier="upper",
        latency_ms=1200,
        ttft_ms=300,
        tokens_per_second=45.5,
        prompt_hash="abc123",
        trace_id="a" * 32,
        status="ok",
        reservation_id=uuid4(),
        escalated_from="fast-small",
        budget_line="experiments",
    )
    return LlmCallRecord(**{**base, **overrides})


async def test_every_column_is_recorded(db_as):  # COST-01
    gateway = db_as("tars_gateway")
    row = record()
    call_id = await record_call(gateway, row)
    got = await execute(
        gateway,
        "SELECT run_id, purpose, provider, model, alias, tokens_in, tokens_out, cache_write,"
        " cache_write_1h, cache_read, batch, usd, price_version, price_tier, latency_ms, ttft_ms,"
        " tokens_per_second, prompt_hash, trace_id, status, reservation_id, escalated_from,"
        " budget_line FROM llm_calls WHERE id = :i",
        i=call_id,
    )
    assert got == [
        (
            row.run_id, "core.smoke", "anthropic", "m1", "fast", 1000, 200, 10, 20, 30, True,
            D("0.0123"), "2031-03", "upper", 1200, 300, 45.5, "abc123", "a" * 32, "ok",
            row.reservation_id, "fast-small", "experiments",
        )
    ]  # fmt: skip


async def test_recorded_row_keeps_its_price_version_after_table_change(db_as, tmp_path):  # COST-02
    gateway = db_as("tars_gateway")
    older = _table(tmp_path, "2031-03")
    newer = _table(tmp_path, "2031-04")
    first = await record_call(gateway, record(price_version=older.version, usd=D("0.5")))
    # the price table changes; later calls carry the new version, the old row is untouched
    await record_call(gateway, record(price_version=newer.version, usd=D("0.6")))
    rows = await execute(gateway, "SELECT id, price_version, usd FROM llm_calls ORDER BY usd")
    assert rows == [(first, "2031-03", D("0.5")), (rows[1][0], "2031-04", D("0.6"))]
    with pytest.raises(InsufficientPrivilege):
        await execute(gateway, "UPDATE llm_calls SET price_version = 'x'")


async def test_local_call_has_no_price_version_and_costs_nothing(db_as):
    gateway = db_as("tars_gateway")
    call_id = await record_call(
        gateway, record(provider="local", price_version=None, usd=D(0), price_tier="base")
    )
    assert await execute(
        gateway, "SELECT price_version, usd FROM llm_calls WHERE id = :i", i=call_id
    ) == [("local", D(0))]
    with pytest.raises(ValueError, match="price version"):
        await record_call(gateway, record(price_version=None, usd=D("0.01")))


async def test_cost_is_rounded_up_never_down_and_negative_is_refused(db_as):
    gateway = db_as("tars_gateway")
    call_id = await record_call(gateway, record(usd=D("0.0000011")))
    assert await execute(gateway, "SELECT usd FROM llm_calls WHERE id = :i", i=call_id) == [
        (D("0.000002"),)
    ]
    with pytest.raises(ValueError, match="negative"):
        await record_call(gateway, record(usd=D("-0.01")))
    with pytest.raises(ValueError):
        await record_call(gateway, record(usd=D("100000000")))


@pytest.mark.parametrize("usd", [0.5, "0.5", 1, True, None, D("NaN"), D("Infinity")])
async def test_a_cost_that_is_not_a_finite_decimal_is_refused(db_as, usd):
    gateway = db_as("tars_gateway")
    with pytest.raises(InvalidAmount):
        await record_call(gateway, record(usd=usd))
    assert await execute(gateway, "SELECT count(*) FROM llm_calls") == [(0,)]


async def test_created_at_may_be_given(db_as):
    gateway = db_as("tars_gateway")
    at = datetime(2031, 3, 10, 12, tzinfo=UTC)
    call_id = await record_call(gateway, record(created_at=at))
    assert await execute(gateway, "SELECT created_at FROM llm_calls WHERE id = :i", i=call_id) == [
        (at,)
    ]


def _table(directory: Path, version: str) -> PriceTable:
    text = (Path(__file__).parents[1] / "fixtures" / "prices_fake.yaml").read_text()
    path = directory / f"{version}.yaml"
    path.write_text(text.replace("version: fake-2031-01-01", f"version: {version}"))
    return load_price_table(path)


async def test_recording_the_same_call_id_twice_adds_one_row(db_as):
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record()  # the same call, recorded again after a lost acknowledgement
    first = await record_call(gateway, row, call_id=call_id)
    again = await record_call(gateway, row, call_id=call_id)
    assert first == again == call_id
    assert await execute(gateway, "SELECT count(*) FROM llm_calls") == [(1,)]


@pytest.mark.parametrize(
    "change",
    [{"status": "schema_failed"}, {"usd": D("0.0124")}, {"run_id": None}, {"tokens_out": 201}],
    ids=["status", "usd", "run_id", "tokens"],
)
async def test_a_different_call_under_an_existing_id_is_refused_and_the_row_kept(db_as, change):
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record()
    await record_call(gateway, row, call_id=call_id)
    with pytest.raises(CallIdConflict) as e:
        await record_call(gateway, record(**{**row.__dict__, **change}), call_id=call_id)
    assert str(call_id) in str(e.value)
    assert await execute(gateway, "SELECT count(*), max(status) FROM llm_calls") == [(1, "ok")]


async def test_the_same_call_without_a_creation_time_matches_its_stored_row(db_as):
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record(created_at=None, run_id=None, reservation_id=None, tokens_per_second=None)
    await record_call(gateway, row, call_id=call_id)
    assert await record_call(gateway, row, call_id=call_id) == call_id


async def test_a_call_id_is_generated_when_none_is_given(db_as):
    gateway = db_as("tars_gateway")
    assert await record_call(gateway, record()) != await record_call(gateway, record())


@pytest.mark.parametrize(
    "change",
    [
        {"trace_id": "short-trace"},  # the column pads it to 32 characters
        {"tokens_per_second": float("nan")},
        {"created_at": datetime(2031, 3, 1, 12, 0, 0)},  # no time zone: local time
        {"created_at": datetime(2031, 3, 1, 12, 0, 0, tzinfo=UTC)},
    ],
    ids=["padded-trace", "nan-speed", "naive-time", "aware-time"],
)
async def test_recording_the_same_call_again_is_never_a_false_conflict(db_as, change):
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record(**change)
    await record_call(gateway, row, call_id=call_id)
    assert await record_call(gateway, row, call_id=call_id) == call_id
    assert await execute(gateway, "SELECT count(*) FROM llm_calls") == [(1,)]


async def test_a_different_creation_time_is_still_a_conflict(db_as):
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record(created_at=datetime(2031, 3, 1, 12, 0, 0, tzinfo=UTC))
    await record_call(gateway, row, call_id=call_id)
    with pytest.raises(CallIdConflict):
        await record_call(
            gateway,
            record(**{**row.__dict__, "created_at": datetime(2031, 3, 1, 12, 0, 1, tzinfo=UTC)}),
            call_id=call_id,
        )


# A creation time without a time zone is stored by the database driver as the process's local
# time (it converts with `astimezone`), so it is compared as that instant.
NAIVE_TIMES = {
    "ordinary": datetime(2031, 3, 1, 12, 0, 0),
    "new-york-spring-gap": datetime(2031, 3, 9, 2, 30),
    "new-york-autumn-fold": datetime(2031, 11, 2, 1, 30),
    "adelaide-autumn-fold": datetime(2031, 4, 6, 2, 30),
    "adelaide-spring-gap": datetime(2031, 10, 5, 2, 30),
}


@pytest.fixture
def process_zone():
    """Set the process's local time zone for one test, and restore it after."""
    before = os.environ.get("TZ")

    def set_zone(name: str) -> None:
        os.environ["TZ"] = name
        time.tzset()

    yield set_zone
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


@pytest.mark.parametrize("at", NAIVE_TIMES)
@pytest.mark.parametrize("zone", ["UTC", "America/New_York", "Australia/Adelaide"])
async def test_a_creation_time_without_a_zone_is_compared_as_the_instant_stored(
    db_as, process_zone, zone, at
):
    process_zone(zone)
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record(created_at=NAIVE_TIMES[at])
    await record_call(gateway, row, call_id=call_id)
    stored = await execute(gateway, "SELECT created_at FROM llm_calls WHERE id = :i", i=call_id)
    assert stored == [(NAIVE_TIMES[at].astimezone(UTC),)]  # what the driver wrote
    assert await record_call(gateway, row, call_id=call_id) == call_id  # the same call
    later = record(**{**row.__dict__, "created_at": NAIVE_TIMES[at] + timedelta(seconds=1)})
    with pytest.raises(CallIdConflict):
        await record_call(gateway, later, call_id=call_id)
    assert await execute(gateway, "SELECT count(*) FROM llm_calls") == [(1,)]


async def test_the_two_readings_of_a_repeated_local_hour_are_two_instants(db_as, process_zone):
    process_zone("America/New_York")
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    first = datetime(2031, 11, 2, 1, 30)  # the clocks go back at 2:00, so 1:30 happens twice
    row = record(created_at=first)
    await record_call(gateway, row, call_id=call_id)
    second = record(**{**row.__dict__, "created_at": first.replace(fold=1)})
    with pytest.raises(CallIdConflict):
        await record_call(gateway, second, call_id=call_id)


async def test_a_time_without_a_zone_matches_the_same_instant_given_with_one(db_as, process_zone):
    process_zone("Australia/Adelaide")
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    naive = datetime(2031, 3, 1, 12, 0, 0)
    row = record(created_at=naive)
    await record_call(gateway, row, call_id=call_id)
    aware = record(**{**row.__dict__, "created_at": naive.astimezone(UTC)})
    assert await record_call(gateway, aware, call_id=call_id) == call_id


@pytest.mark.parametrize("at", [datetime.max, datetime.min], ids=["max", "min"])
async def test_the_drivers_infinity_markers_are_the_same_call_again(db_as, process_zone, at):
    process_zone("Australia/Adelaide")
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    row = record(created_at=at)
    await record_call(gateway, row, call_id=call_id)
    assert await record_call(gateway, row, call_id=call_id) == call_id


EAST, WEST = timezone(timedelta(hours=5)), timezone(timedelta(hours=-5))

# Times with a zone at the two instants the driver writes as infinities: the last microsecond
# of year 9999 and the first of year 1, in UTC.
EDGE_INSTANTS = {
    "last-utc": (datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC), "infinity"),
    "last-west": (datetime(9999, 12, 31, 18, 59, 59, 999999, tzinfo=WEST), "infinity"),
    "first-utc": (datetime(1, 1, 1, tzinfo=UTC), "-infinity"),
    "first-east": (datetime(1, 1, 1, 5, tzinfo=EAST), "-infinity"),
}


@pytest.mark.parametrize("at", EDGE_INSTANTS)
async def test_a_time_at_an_infinity_instant_is_the_same_call_again(db_as, at):
    gateway = db_as("tars_gateway")
    call_id = uuid4()
    when, stored = EDGE_INSTANTS[at]
    row = record(created_at=when)
    await record_call(gateway, row, call_id=call_id)
    assert await execute(
        gateway, "SELECT created_at::text FROM llm_calls WHERE id = :i", i=call_id
    ) == [(stored,)]
    assert await record_call(gateway, row, call_id=call_id) == call_id
    step = timedelta(microseconds=1 if stored == "-infinity" else -1)
    near = record(**{**row.__dict__, "created_at": when + step})  # one microsecond inside
    with pytest.raises(CallIdConflict):
        await record_call(gateway, near, call_id=call_id)
