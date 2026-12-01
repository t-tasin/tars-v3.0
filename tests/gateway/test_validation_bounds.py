"""Applying a schema to an output is bounded by the work actually done (the evaluator's step
budget), stops at the first few failures, never formats the output or the schema, and never
runs on the event loop.

Measured on the development machine with the earlier approach (a third-party validator behind
a pre-estimate of the work), within every cap and limit then in force:
  `not` over a 60 KB description in an `anyOf`, per value:     1.04 s
  the same with a non-ASCII description:                         0.78 s
  ten `not`-over-`anyOf` levels with a 58 KB description:       1.88 s
  `oneOf` of two always-valid 30 KB subschemas, per value:       0.99 s
  20 `anyOf` branches against a 2 MB string of wide characters:  0.24 s, 343 MB traced
and three ordinary answers were refused as too large for their schema.
"""

import asyncio
import json
import threading
import time
import tracemalloc

import pytest

from tars.gateway.schema_check import (
    MAX_REPORTED_ERRORS,
    MAX_SCHEMA_NODES,
    VALIDATION_BUDGET,
    build_validator,
    check_output,
)
from tests.gateway.helpers import TRIAGE_SCHEMA, all_calls, req, reservations, result

TOO_LARGE = (None, ["output is too large for the schema"])
MAX_TOKENS = 128_000
SECONDS = 0.25
PEAK_BYTES = 100 * 1024 * 1024


def measured(schema: dict, text: str, max_tokens: int = MAX_TOKENS):
    """`check_output` on `text`, with its wall-clock time and traced peak memory."""
    validator = build_validator(schema)
    started = time.perf_counter()
    out = check_output(validator, text, max_tokens)
    elapsed = time.perf_counter() - started  # timed without tracing, which slows Python down
    tracemalloc.start()
    try:
        assert check_output(validator, text, max_tokens) == out
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, elapsed, peak


# ---- the shapes that were slow or large with the earlier approach


def per_value(sub: dict, count: int) -> tuple[dict, str]:
    schema = {"type": "object", "additionalProperties": sub}
    return schema, json.dumps({f"k{i}": i for i in range(count)})


def chain(description: str) -> dict:
    sub: dict = {"description": description}
    for _ in range(10):
        sub = {"not": {"anyOf": [sub]}}
    return {"anyOf": [sub]}


HOSTILE = {
    "not-60kb-description": lambda: per_value(
        {"anyOf": [{"not": {"description": "d" * 60_000}}, True]}, 9_000
    ),
    "not-60kb-wide-description": lambda: per_value(
        {"anyOf": [{"not": {"description": "é" * 30_000}}, True]}, 9_000
    ),
    "not-anyof-chain": lambda: per_value(chain("d" * 58_000), 1_700),
    "not-anyof-chain-wide": lambda: per_value(chain("é" * 29_000), 1_700),
    "oneof-two-30kb": lambda: per_value(
        {
            "anyOf": [
                {"oneOf": [{"description": "a" * 30_000}, {"description": "b" * 30_000}]},
                True,
            ]
        },
        7_000,
    ),
    "anyof-20-wide-string": lambda: (
        {"anyOf": [{"type": "array"}] * 20},
        json.dumps({"a": "\u0080" * 1_000_000 + "\U0001f600"}, ensure_ascii=False),
    ),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_the_shapes_that_were_slow_are_fast_and_small(name):
    schema, text = HOSTILE[name]()
    (data, errors), elapsed, peak = measured(schema, text)
    assert (data is None) == bool(errors)
    assert elapsed < SECONDS and peak < PEAK_BYTES


# ---- ordinary answers that the pre-estimate refused


def records_answer() -> tuple[dict, dict]:
    """30 properties, four of them lists of small records: about 17 KB."""
    record = {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "name": {"type": "string"},
            "ok": {"type": "boolean"},
        },
        "required": ["id", "name"],
    }
    props: dict = {f"p{i}": {"type": "string"} for i in range(26)}
    for j in range(4):
        props[f"list{j}"] = {"type": "array", "items": record}
    schema = {"type": "object", "properties": props, "required": list(props)[:10]}
    out: dict = {f"p{i}": f"value {i}" for i in range(26)}
    for j in range(4):
        out[f"list{j}"] = [{"id": k, "name": f"n{k}", "ok": True} for k in range(110)]
    return schema, out


def series_answer() -> tuple[dict, dict]:
    """30 properties and a series of 2,500 numbers: about 23 KB."""
    props: dict = {f"p{i}": {"type": "string"} for i in range(30)}
    props["series"] = {"type": "array", "items": {"type": "number"}}
    out: dict = {f"p{i}": f"v{i}" for i in range(30)}
    out["series"] = [round(1000 + i * 0.37, 2) for i in range(2500)]
    return {"type": "object", "properties": props}, out


def wide_records_answer() -> tuple[dict, dict]:
    """A schema of weight 221 under the old estimate, and a 100 KB answer of record lists."""
    record = {
        "type": "object",
        "properties": {f"f{i}": {"type": ["string", "null"], "maxLength": 200} for i in range(12)},
        "required": [f"f{i}" for i in range(6)],
        "additionalProperties": False,
    }
    props = {f"list{j}": {"type": "array", "items": record, "maxItems": 100} for j in range(10)}
    schema = {"type": "object", "properties": props, "required": list(props)}
    out = {
        f"list{j}": [{f"f{i}": f"text {j} {k} {i}" for i in range(12)} for k in range(40)]
        for j in range(10)
    }
    return schema, out


LEGITIMATE = {"records": records_answer, "series": series_answer, "wide": wide_records_answer}


@pytest.mark.parametrize("name", LEGITIMATE)
def test_ordinary_answers_are_accepted(name):
    schema, out = LEGITIMATE[name]()
    (data, errors), elapsed, _ = measured(schema, json.dumps(out))
    assert errors == [] and data == out
    assert elapsed < SECONDS


# ---- the worst case the budget allows


def at_the_node_cap() -> dict:
    """As many nodes as allowed, in the shape that costs the most per element: each element
    of an array is tried against a long list of failing branches."""
    branches = [{"const": 10**6 + i} for i in range(MAX_SCHEMA_NODES - 6)]
    items = {"anyOf": [*branches, {"type": "integer"}]}
    return {"type": "object", "properties": {"a": {"type": "array", "items": items}}}


def test_a_schema_at_the_node_cap_against_an_output_at_the_byte_cap_ends_within_the_budget():
    numbers = list(range(1_000_000, 1_000_000 + 227_000))  # just under the byte cap
    text = json.dumps({"a": numbers})
    assert 2_000_000 < len(text) <= 16 * MAX_TOKENS + 4096
    (data, errors), elapsed, peak = measured(at_the_node_cap(), text)
    assert (data, errors) == TOO_LARGE
    assert elapsed < SECONDS and peak < PEAK_BYTES


def test_the_budget_allows_a_large_ordinary_answer():
    schema, _ = records_answer()
    out = {f"p{i}": f"value {i}" for i in range(26)}
    for j in range(4):
        out[f"list{j}"] = [{"id": k, "name": f"name {k}", "ok": k % 2 == 0} for k in range(2_000)]
    text = json.dumps(out)
    assert len(text) > 250_000
    (data, errors), elapsed, _ = measured(schema, text)
    assert errors == [] and data == out and elapsed < SECONDS


def test_the_budget_is_a_named_count_of_steps():
    assert isinstance(VALIDATION_BUDGET, int) and VALIDATION_BUDGET > 100_000


# ---- what failures say


def test_failures_are_few_and_never_contain_the_output_or_the_schema_text():
    marker = "SECRET-MARKER-" + "m" * 40
    schema = {
        "type": "object",
        "description": marker,
        "properties": {"a": {"type": "integer", "description": marker}},
        "additionalProperties": {"type": "integer", "title": marker},
    }
    text = json.dumps({"a": marker, **{f"{marker}{i}": marker for i in range(500)}})
    data, errors = check_output(build_validator(schema), text, 100_000)
    assert data is None and 1 <= len(errors) <= MAX_REPORTED_ERRORS
    assert errors[0] == "/a: type constraint failed"
    assert all(e == "/*: type constraint failed" for e in errors[1:])
    assert "SECRET" not in repr(errors)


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


async def test_a_budget_failure_is_a_schema_failure_with_the_single_retry(gw, fake):
    text = json.dumps({"a": list(range(1_000_000, 1_000_000 + 200_000))})
    fake.script = [result(text), result('{"a": [1]}')]
    out = await gw.call(req(alias="fix-cheap", output_schema=at_the_node_cap(), max_tokens=128_000))
    assert out.output == {"a": [1]} and len(fake.requests) == 2
    assert "too large for the schema" in fake.requests[1].messages[-1]["content"]
