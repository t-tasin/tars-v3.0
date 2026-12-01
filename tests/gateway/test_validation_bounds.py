"""Applying a schema to an output is bounded by what the output weighs in bytes as well as in
values, stops at the first few errors, and never runs on the event loop.

Measured before the bound existed (this machine, within every other cap):
  anyOf of 1,990 branches against a 2 MB string:   6.4 s, 1.1 GB peak
  900 x `not` under allOf against a 2 MB string:   3.0 s, 1.1 GB peak
"""

import asyncio
import json
import threading
import time
import tracemalloc

import pytest

from tars.gateway.schema_check import (
    MAX_REPORTED_ERRORS,
    MAX_VALIDATION_BYTE_WORK,
    MAX_VALIDATION_WORK,
    build_validator,
    check_output,
)
from tests.gateway.helpers import TRIAGE_SCHEMA, all_calls, req, reservations, result

TOO_LARGE = (None, ["output is too large for the schema"])


def wide_any_of() -> dict:
    branches = [{"type": "integer"}] * 1990
    return {"type": "object", "properties": {"a": {"anyOf": branches}}}


def many_nots() -> dict:
    inner = {"type": "string", "allOf": [{"not": {"type": "string"}}] * 900}
    return {"type": "object", "properties": {"a": inner}}


SHAPES = {"any-of": wide_any_of, "not-in-all-of": many_nots}


@pytest.mark.parametrize("shape", SHAPES)
def test_the_measured_cases_are_refused_before_validation_starts(shape):
    validator = build_validator(SHAPES[shape]())
    text = json.dumps({"a": "x" * 2_048_000})
    started = time.perf_counter()
    assert check_output(validator, text, 128_000) == TOO_LARGE
    assert time.perf_counter() - started < 1.0  # was 3 to 6 s


@pytest.mark.parametrize("shape", SHAPES)
def test_the_worst_input_at_the_byte_limit_is_fast_and_small(shape):
    """Wall-clock bound generous for CI; measured 0.09 s and about 90 MB peak here."""
    validator = build_validator(SHAPES[shape]())
    size = MAX_VALIDATION_BYTE_WORK // validator.nodes - 50
    text = json.dumps({"a": "x" * size})
    tracemalloc.start()
    started = time.perf_counter()
    data, errors = check_output(validator, text, 128_000)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert errors and errors[0].endswith("constraint failed")  # it does not validate
    assert elapsed < 1.0 and peak < 200 * 1024 * 1024


def test_the_worst_input_at_the_value_limit_is_fast():
    branches = [{"const": 10**6 + i} for i in range(1900)]
    items = {"anyOf": [*branches, {"type": "integer"}]}
    schema = {
        "type": "object",
        "properties": {"a": {"type": "array", "items": items}},
    }
    validator = build_validator(schema)
    count = MAX_VALIDATION_WORK // validator.nodes - 3
    text = json.dumps({"a": [*range(count - 1), "x"]})  # the last element is the only failure
    started = time.perf_counter()
    data, errors = check_output(validator, text, 128_000)
    assert time.perf_counter() - started < 1.0
    assert data is None and errors == [f"/a/{count - 1}: anyOf constraint failed"]


def test_errors_are_few_and_never_contain_the_output():
    validator = build_validator({"type": "object", "properties": {"a": {"type": "integer"}}})
    marker = "SECRET-MARKER-" + "m" * 40
    text = json.dumps({"a": marker, "b": marker})
    data, errors = check_output(validator, text, 1000)
    assert data is None and errors == ["/a: type constraint failed"]
    many = build_validator({"type": "array", "items": {"type": "integer"}})
    # an output must be an object, so use an object of invalid values
    obj = build_validator({"type": "object", "additionalProperties": {"type": "integer"}})
    text = json.dumps({f"k{i}": marker for i in range(500)})
    data, errors = check_output(obj, text, 1000)
    assert len(errors) <= MAX_REPORTED_ERRORS and marker not in repr(errors)
    assert many is not None


def test_only_as_many_errors_as_are_reported_are_pulled_from_the_library():
    pulled = []

    class Lazy:
        nodes = 1

        def iter_errors(self, data):
            for i in range(10_000):
                pulled.append(i)
                yield type("E", (), {"absolute_path": [i], "validator": "type"})()

    data, errors = check_output(Lazy(), '{"a": 1}', 1000)
    assert data is None and len(errors) == len(pulled) == MAX_REPORTED_ERRORS


def test_messages_and_contexts_of_library_errors_are_never_read():
    class Poison:
        absolute_path = ["a"]
        validator = "type"

        @property
        def message(self):
            raise AssertionError("message read")

        @property
        def context(self):
            raise AssertionError("context read")

    class Stub:
        nodes = 1

        def iter_errors(self, data):
            yield Poison()

    assert check_output(Stub(), "{}", 100) == (None, ["/a: type constraint failed"])


# ---- off the event loop


async def test_validation_does_not_block_the_event_loop(gw, fake, monkeypatch):
    release = threading.Event()
    in_thread = threading.Event()

    def slow_check(validator, text, max_tokens):
        in_thread.set()
        release.wait(10)
        return {"category": "bug"}, []

    monkeypatch.setattr("tars.gateway.service.check_output", slow_check)
    fake.script = [result('{"category":"bug"}')]
    call = asyncio.create_task(gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA)))
    assert await asyncio.to_thread(in_thread.wait, 10)
    ticks = 0
    for _ in range(50):  # the loop keeps serving other coroutines while the check runs
        await asyncio.sleep(0)
        ticks += 1
    assert ticks == 50 and not call.done()
    release.set()
    assert (await call).output == {"category": "bug"}


async def test_cancelled_during_the_validation_thread_the_call_is_still_recorded_and_settled(
    build_gateway, fake, gw_db, monkeypatch
):
    release = threading.Event()
    in_thread = threading.Event()

    def slow_check(validator, text, max_tokens):
        in_thread.set()
        release.wait(10)
        return {"category": "bug"}, []

    monkeypatch.setattr("tars.gateway.service.check_output", slow_check)
    gw = build_gateway()
    fake.script = [result('{"category":"bug"}', tokens_in=1000, tokens_out=500)]
    task = asyncio.create_task(gw.call(req(alias="fix-cheap", output_schema=TRIAGE_SCHEMA)))
    assert await asyncio.to_thread(in_thread.wait, 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await gw.aclose()
    ((_, state, _, settled),) = await reservations(gw_db)
    assert state == "settled" and settled is not None and settled > 0
    (row,) = await all_calls(gw_db)
    assert row.status == "ok"
