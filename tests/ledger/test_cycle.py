from datetime import UTC, datetime, timedelta

import pytest

from tars.ledger.cycle import (
    CycleBounds,
    CycleConfig,
    CycleConfigError,
    load_cycle_config,
    propose_next_cycle,
)


def dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


FIRST = {
    "TARS_CYCLE_START_AT": "2031-03-02T00:00:00+00:00",
    "TARS_CYCLE_END_AT": "2031-04-05T00:00:00+00:00",
    "TARS_CYCLE_START_DAY": "5",
}  # fictitious values


def test_first_cycle_from_server_config_is_34_days():  # COST-17
    b = load_cycle_config(FIRST).current_bounds()
    assert b == CycleBounds(dt("2031-03-02T00:00Z"), dt("2031-04-05T00:00Z"), confirmed=True)
    assert b.length == timedelta(days=34)
    assert b.contains(dt("2031-04-04T23:59:59Z")) and not b.contains(dt("2031-04-05T00:00:00Z"))


def test_start_is_inclusive_and_before_start_is_outside():
    b = load_cycle_config(FIRST).current_bounds()
    assert b.contains(dt("2031-03-02T00:00:00Z"))
    assert not b.contains(dt("2031-03-01T23:59:59Z"))


def test_contains_compares_instants_not_offsets():
    b = load_cycle_config(FIRST).current_bounds()
    assert b.contains(dt("2031-04-04T18:59:59-05:00"))  # 23:59:59 UTC on the 4th
    assert not b.contains(dt("2031-04-04T19:00:00-05:00"))  # exactly 00:00 UTC on the 5th


@pytest.mark.parametrize(
    "env_patch",
    [
        {"TARS_CYCLE_END_AT": "2031-04-05T00:00:00"},  # naive
        {"TARS_CYCLE_START_AT": "2031-03-02T00:00:00"},  # naive
        {"TARS_CYCLE_END_AT": "2031-03-01T00:00:00+00:00"},  # before start
        {"TARS_CYCLE_END_AT": "2031-03-02T00:00:00+00:00"},  # equal to start
        {"TARS_CYCLE_END_AT": "2031-04-05T15:00:00+00:00"},  # not midnight UTC
        {"TARS_CYCLE_START_AT": "2031-03-02T00:00:01+00:00"},  # a second past midnight
        {"TARS_CYCLE_END_AT": "2031-04-05T00:00:00-05:00"},  # midnight elsewhere, 05:00 UTC
        {"TARS_CYCLE_START_DAY": "32"},
        {"TARS_CYCLE_START_DAY": "0"},
        {"TARS_CYCLE_START_DAY": "five"},
        {"TARS_CYCLE_END_AT": ""},
        {"TARS_CYCLE_END_AT": "next tuesday"},
    ],
)
def test_bad_cycle_config_rejected(env_patch):
    with pytest.raises(CycleConfigError):
        load_cycle_config({**FIRST, **env_patch})


@pytest.mark.parametrize("missing", sorted(FIRST))
def test_missing_cycle_setting_rejected(missing):
    env = {k: v for k, v in FIRST.items() if k != missing}
    with pytest.raises(CycleConfigError):
        load_cycle_config(env)


def test_offsets_that_are_midnight_utc_are_accepted():
    env = {**FIRST, "TARS_CYCLE_END_AT": "2031-04-05T05:00:00+05:00"}
    assert load_cycle_config(env).end_at == dt("2031-04-05T00:00Z")


@pytest.mark.parametrize(
    ("prev_end", "day", "expected_end"),
    [
        ("2031-04-05T00:00Z", 5, "2031-05-05T00:00Z"),
        ("2031-01-31T00:00Z", 31, "2031-02-28T00:00Z"),  # clamps to month end
        ("2031-02-28T00:00Z", 31, "2031-03-31T00:00Z"),
        ("2031-04-05T00:00Z", 2, "2031-05-02T00:00Z"),
        ("2031-04-05T00:00Z", 20, "2031-04-20T00:00Z"),  # later in the same month
        ("2031-12-20T00:00Z", 5, "2032-01-05T00:00Z"),  # across the year
        ("2032-01-31T00:00Z", 30, "2032-02-29T00:00Z"),  # leap year
    ],
)
def test_propose_next_cycle_clamps_short_month(prev_end, day, expected_end):  # COST-17
    b = propose_next_cycle(dt(prev_end), day)
    assert b.start == dt(prev_end) and b.end == dt(expected_end) and b.confirmed is False


def test_proposal_end_is_strictly_after_the_previous_end():
    # the day matches the previous end's own day: the next one is a month later, not zero days
    b = propose_next_cycle(dt("2031-04-05T00:00Z"), 5)
    assert b.end > b.start and b.length == timedelta(days=30)


def test_propose_next_cycle_rejects_non_midnight_end():
    with pytest.raises(CycleConfigError):
        propose_next_cycle(dt("2031-04-05T15:00Z"), 5)
    with pytest.raises(CycleConfigError):
        propose_next_cycle(dt("2031-04-05T00:00-05:00"), 5)


@pytest.mark.parametrize("day", [0, 32, -1])
def test_propose_next_cycle_rejects_a_bad_day(day):
    with pytest.raises(CycleConfigError):
        propose_next_cycle(dt("2031-04-05T00:00Z"), day)


def test_naive_datetimes_are_errors_everywhere():
    naive = datetime(2031, 4, 5)
    with pytest.raises(CycleConfigError):
        propose_next_cycle(naive, 5)
    with pytest.raises(CycleConfigError):
        load_cycle_config(FIRST).current_bounds().contains(naive)
    with pytest.raises(CycleConfigError):
        CycleBounds(datetime(2031, 3, 2), dt("2031-04-05T00:00Z"), confirmed=True)
    with pytest.raises(CycleConfigError):
        CycleConfig(naive, dt("2031-05-05T00:00Z"), 5)


def test_bounds_must_end_after_they_start():
    with pytest.raises(CycleConfigError):
        CycleBounds(dt("2031-04-05T00:00Z"), dt("2031-04-05T00:00Z"), confirmed=False)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2031-03-02T01:00Z", "2031-04-05T00:00Z"),
        ("2031-03-02T00:00Z", "2031-04-05T01:00Z"),
        ("2031-03-02T00:00:30Z", "2031-04-05T00:00Z"),
    ],
)
def test_bounds_must_sit_on_midnight_utc(start, end):
    with pytest.raises(CycleConfigError):
        CycleBounds(dt(start), dt(end), confirmed=True)


def test_bounds_given_with_an_offset_are_stored_as_utc():
    b = CycleBounds(dt("2031-03-02T02:00+02:00"), dt("2031-04-04T20:00-04:00"), confirmed=True)
    assert b.start == dt("2031-03-02T00:00Z") and b.start.utcoffset() == timedelta(0)
    assert b.end == dt("2031-04-05T00:00Z") and b.end.utcoffset() == timedelta(0)
    assert b.start.tzinfo is UTC and b.end.tzinfo is UTC


def test_changing_start_day_moves_only_the_proposal():  # COST-17
    c = load_cycle_config({**FIRST, "TARS_CYCLE_START_DAY": "20"})
    assert c.current_bounds() == load_cycle_config(FIRST).current_bounds()
    assert propose_next_cycle(c.current_bounds().end, c.start_day).end == dt("2031-04-20T00:00Z")


def test_proposal_is_returned_in_utc():
    assert propose_next_cycle(dt("2031-04-05T05:00+05:00"), 5).start.tzinfo == UTC
