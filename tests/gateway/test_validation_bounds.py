"""Checking an output against a schema is bounded end to end: the output's size is capped
before parsing (`MAX_OUTPUT_BYTES`), number literals are bounded in length, and every step of
the evaluation, including the scan for values that cannot be returned, is charged against the
step budget before it runs. The tests assert step counts, which do not depend on the machine,
and one calibration test checks that no known shape costs more per step than the figure the
budget was derived from. Wall-clock limits elsewhere are deliberately generous.

Measured on the development machine with earlier approaches, within the caps then in force:
  a third-party validator, `not` over a 60 KB description, per value:         1.04 s
  the same, ten `not`-over-`anyOf` levels with a 58 KB description:          1.88 s
  the same, 20 `anyOf` branches against a 2 MB string of wide characters:    0.24 s, 343 MB
  the first metered evaluator, 27 `multipleOf` divisors of 2,150 digits
    against 477 integers of 4,300 digits (quadratic arithmetic charged
    linearly):                                                               1.18 s
  the same, arrays compared against 50 array `enum` entries (queued
    comparisons not charged):                                                0.35 s
  parsing 2 MB of arrays nested 30 deep:                                     0.30 s, 88 MB
"""

import asyncio
import gc
import json
import threading
import time
import tracemalloc

import pytest

from tars.gateway.schema_check import (
    MAX_OUTPUT_BYTES,
    MAX_OUTPUT_DEPTH,
    MAX_REPORTED_ERRORS,
    MAX_SCHEMA_NODES,
    MEASURED_SECONDS_PER_STEP,
    VALIDATION_BUDGET,
    _parse,
    build_validator,
    check_output,
)
from tars.gateway.schema_eval import BUDGET_EXCEEDED, evaluate
from tests.gateway.helpers import TRIAGE_SCHEMA, all_calls, req, reservations, result

TOO_LARGE = (None, ["output is too large for the schema"])
MAX_TOKENS = 128_000
GENEROUS_SECONDS = 1.0  # backed by the step counts; only catches something badly wrong
PEAK_BYTES = 100 * 1024 * 1024
CAP = MAX_OUTPUT_BYTES - 64


def steps_for(schema: dict, text: str) -> int:
    data = _parse(text)
    return evaluate(schema, data, budget=VALIDATION_BUDGET, max_depth=MAX_OUTPUT_DEPTH).steps_used


def measured(schema: dict, text: str, max_tokens: int = MAX_TOKENS):
    """`check_output` on `text`: its result, the best of three times, and the traced peak."""
    validator = build_validator(schema)
    out = check_output(validator, text, max_tokens)
    elapsed = 1e9
    for _ in range(3):  # timed without tracing, which slows Python down
        started = time.perf_counter()
        check_output(validator, text, max_tokens)
        elapsed = min(elapsed, time.perf_counter() - started)
    tracemalloc.start()
    try:
        assert check_output(validator, text, max_tokens) == out
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, elapsed, peak


def fill(unit: str) -> str:
    """`{"a": [unit, unit, ...]}` as close to the byte cap as whole units allow."""
    n = (CAP - 8) // (len(unit.encode()) + 1)
    return '{"a":[' + ",".join([unit] * n) + "]}"


def items(sub: dict) -> dict:
    return {"type": "object", "properties": {"a": {"items": sub}}}


# ---- shapes that were slow or large with earlier approaches


def per_value(sub: dict, count: int) -> tuple[dict, str]:
    schema = {"type": "object", "additionalProperties": sub}
    return schema, json.dumps({f"k{i}": i for i in range(count)})


def chain(description: str) -> dict:
    sub: dict = {"description": description}
    for _ in range(10):
        sub = {"not": {"anyOf": [sub]}}
    return {"anyOf": [sub]}


LONG_DIVISOR = int("3" + "1" * 2149)


HOSTILE = {
    "not-60kb-description": lambda: per_value(
        {"anyOf": [{"not": {"description": "d" * 60_000}}, True]}, 9_000
    ),
    "not-60kb-wide-description": lambda: per_value(
        {"anyOf": [{"not": {"description": "\u00e9" * 30_000}}, True]}, 9_000
    ),
    "not-anyof-chain": lambda: per_value(chain("d" * 58_000), 1_700),
    "not-anyof-chain-wide": lambda: per_value(chain("\u00e9" * 29_000), 1_700),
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
        json.dumps({"a": "\u0080" * (CAP // 2 - 20) + "\U0001f600"}, ensure_ascii=False),
    ),
    "anyof-1990-string": lambda: (
        {"type": "object", "properties": {"a": {"anyOf": [{"type": "integer"}] * 1990}}},
        json.dumps({"a": "x" * (CAP - 20)}),
    ),
    "not-900-under-allof-string": lambda: (
        {
            "type": "object",
            "properties": {"a": {"type": "string", "allOf": [{"not": {"type": "string"}}] * 900}},
        },
        json.dumps({"a": "x" * (CAP - 20)}),
    ),
    "long-integers-output": lambda: (
        items({"not": {"anyOf": [{"multipleOf": 7 + i} for i in range(27)]}}),
        json.dumps({"a": [int("7" * 4300)] * 100}),
    ),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_the_shapes_that_were_slow_are_cheap(name):
    schema, text = HOSTILE[name]()
    assert len(text.encode()) <= MAX_OUTPUT_BYTES
    (data, errors), elapsed, peak = measured(schema, text)
    assert (data is None) == bool(errors)
    if data is not None or errors[0].endswith("constraint failed"):
        assert steps_for(schema, text) <= VALIDATION_BUDGET
    assert elapsed < GENEROUS_SECONDS and peak < PEAK_BYTES


def test_the_long_integer_case_is_refused_before_any_arithmetic():
    schema, text = HOSTILE["long-integers-output"]()
    assert check_output(build_validator(schema), text, MAX_TOKENS) == (
        None,
        ["output has a number that is too long"],
    )
    long_divisors = items({"not": {"anyOf": [{"multipleOf": LONG_DIVISOR + i} for i in range(27)]}})
    result = evaluate(long_divisors, {"a": [int("7" * 4300)] * 477}, budget=VALIDATION_BUDGET)
    assert result.failures[0].keyword == "value_not_json" and result.steps_used < 300


def test_the_array_equality_case_stops_at_the_budget():
    entries = [[*range(199), 10**6 + i] for i in range(50)]
    schema = items({"not": {"enum": entries}})
    text = fill(json.dumps(list(range(200))).replace(" ", ""))
    data = _parse(text)
    result = evaluate(schema, data, budget=VALIDATION_BUDGET, max_depth=MAX_OUTPUT_DEPTH)
    assert result.failures[0].keyword == BUDGET_EXCEEDED
    assert VALIDATION_BUDGET < result.steps_used < VALIDATION_BUDGET + 300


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
    (data, errors), _, _ = measured(schema, json.dumps(out))
    assert errors == [] and data == out
    assert steps_for(schema, json.dumps(out)) < VALIDATION_BUDGET // 4


# ---- the costliest shapes known: each runs until the budget stops it


def at_the_node_cap() -> dict:
    """As many nodes as allowed, in the shape that costs the most per element: each element
    of an array is tried against a long list of failing branches."""
    branches = [{"const": 10**6 + i} for i in range(MAX_SCHEMA_NODES - 6)]
    return items({"anyOf": [*branches, {"type": "integer"}]})


def many_keywords() -> tuple[dict, str]:
    node = {
        "type": ["integer", "number"], "minimum": 0, "maximum": 100, "exclusiveMinimum": -1,
        "exclusiveMaximum": 101, "multipleOf": 1, "minLength": 0, "maxLength": 9, "minItems": 0,
        "maxItems": 3, "minProperties": 0, "maxProperties": 3, "title": "t", "description": "d",
        "$comment": "c", "default": 0, "examples": [], "enum": list(range(100)),
    }  # fmt: skip
    return items(node), fill("99")


def nested_items() -> tuple[dict, str]:
    sub: dict = {"type": "integer"}
    for _ in range(29):
        sub = {"items": sub}
    return items(sub), fill("[" * 29 + "1" + "]" * 29)


TYPE_NAMES = ["null", "boolean", "object", "array", "string", "integer", "number"]


def deep_paths() -> tuple[dict, str]:
    """Each item's path is copied from a long schema path."""
    sub: dict = {"items": {"type": "integer"}}
    for _ in range(28):
        sub = {"properties": {"a": sub}}
    body = ",".join(["1"] * ((CAP - 200) // 2))
    text = '{"a":' * 29 + "[" + body + "]" + "}" * 29
    return {"type": "object", "properties": {"a": sub}}, text


WORST = {
    "node-cap-anyof": lambda: (at_the_node_cap(), fill("1000000")),
    "array-enum": lambda: (
        items({"not": {"enum": [[*range(199), 10**6 + i] for i in range(50)]}}),
        fill(json.dumps(list(range(200))).replace(" ", "")),
    ),
    "short-array-enum": lambda: (
        items({"not": {"enum": [[0] * 9 + [1000 + i] for i in range(100)]}}),
        fill("[" + ",".join(["0"] * 10) + "]"),
    ),
    "many-keywords": many_keywords,
    "one-of-many": lambda: (items({"oneOf": [{"type": "string"}] * 1990 + [True]}), fill("1")),
    "additional-properties": lambda: (
        {
            "type": "object",
            "additionalProperties": {
                "type": "integer",
                "minimum": 0,
                "maximum": 10**9,
                "multipleOf": 1,
            },
        },
        json.dumps({f"k{i}": i for i in range(CAP // 17)}),
    ),
    "empty-arrays": lambda: ({"type": "object"}, fill("[]")),
    "nested-items": nested_items,
    "float-multiple": lambda: (items({"multipleOf": 5e-324}), fill("1.7976931348623157e308")),
    "wide-strings": lambda: (items({"type": "string"}), fill('"\u00e9\u00e9\u00e9"')),
    "type-list-matching-last": lambda: (
        items(
            {
                "type": TYPE_NAMES,
                "anyOf": [{"type": TYPE_NAMES}] * 3,
                "allOf": [{"type": TYPE_NAMES}] * 3,
            }
        ),
        fill("1.5"),
    ),
    "if-then-type-lists": lambda: (
        items({"if": {"type": TYPE_NAMES}, "then": {"type": TYPE_NAMES}, "else": False}),
        fill("1.5"),
    ),
    "deep-schema-paths": deep_paths,
}


@pytest.mark.parametrize("name", WORST)
def test_the_costliest_shapes_stop_at_the_budget_within_the_caps(name):
    schema, text = WORST[name]()
    assert len(text.encode()) <= MAX_OUTPUT_BYTES
    data = _parse(text)
    result = evaluate(schema, data, budget=VALIDATION_BUDGET, max_depth=MAX_OUTPUT_DEPTH)
    assert result.failures[0].keyword == BUDGET_EXCEEDED
    assert VALIDATION_BUDGET < result.steps_used < VALIDATION_BUDGET + 300
    (out, errors), elapsed, peak = measured(schema, text)
    assert (out, errors) == TOO_LARGE
    assert elapsed < GENEROUS_SECONDS and peak < PEAK_BYTES


def wide_object(value: str) -> str:
    """One object with as many short keys as fit the byte cap."""
    n = (CAP - 2) // (len(value) + 10)
    return "{" + ",".join(f'"{i:06d}":{value}' for i in range(n)) + "}"


# Shapes whose cost is mostly the scan, which is charged per container and per entry.
SCANNED = {
    "wide-object-of-integers": lambda: (True, wide_object("1")),
    "wide-object-of-empty-arrays": lambda: (True, wide_object("[]")),
    "integer-list": lambda: ({"type": "object"}, fill("0")),
    "small-objects": lambda: ({"type": "object"}, fill('{"k":0}')),
    "one-key-objects-in-lists": lambda: ({"type": "object"}, fill('[{"k":[]}]')),
}

# A fixed piece of plain Python work, timed next to each shape so that both see the same
# machine at the same moment. On the machine the cost per step was measured on (Apple M1 Pro,
# Python 3.12) it takes 14.0 ms, so the budget assumes a step costs at most
# MEASURED_SECONDS_PER_STEP / REFERENCE_SECONDS = 25.0e-6 of one run of it.
#
# Times are the thread's processor time, so a wait for a core while other processes run is not
# counted; a ratio of two times on one clock does not depend on how that clock counts (on
# that machine, processor time reads about a third above wall time). Measured ratios, best of
# five: the costliest shape (`integer-list`, the one the
# figure came from) 23.6e-6 to 24.6e-6, whether the machine was idle or had 20 busy processes
# on its 10 cores; with object keys charged a quarter step instead of half,
# `wide-object-of-integers` rises to 32.6e-6 to 33.9e-6. The limit, 1.15 times the assumption
# (28.75e-6), sits between the two. Charging a list of type names once instead of per name
# raises `type-list-matching-last` only to 25.9e-6, inside the limit, so that charge is pinned
# by its own test in test_schema_eval.py.
REFERENCE_SECONDS = 14.0e-3
ASSUMED_RATIO = MEASURED_SECONDS_PER_STEP / REFERENCE_SECONDS
RATIO_LIMIT = 1.15 * ASSUMED_RATIO


def reference_work() -> int:
    n = 0
    for x in [0, "a", [], {}] * 50_000:
        if isinstance(x, float):
            n -= 1
        elif isinstance(x, int):
            n += 1
        elif isinstance(x, str):
            n += x.isascii()
    return n


def cpu_seconds(work) -> float:
    """The processor time this thread spent on `work`: time the thread waited for a core
    while other processes ran is not counted."""
    started = time.thread_time()
    work()
    return time.thread_time() - started


def interleaved_best(work, runs: int = 5) -> tuple[float, float]:
    """Best times of `work` and of the reference, run in turn."""
    best_work = best_reference = 1e9
    for _ in range(runs):
        best_reference = min(best_reference, cpu_seconds(reference_work))
        best_work = min(best_work, cpu_seconds(work))
    return best_work, best_reference


def test_no_known_shape_costs_more_per_step_than_the_budget_assumes():
    """The budget was derived from the cost of a step on the costliest shape. Each shape's
    cost per step, as a fraction of the reference run next to it, must stay within the limit
    above: a failure means a charge is too low for the work it pays for."""
    shapes = {**WORST, **SCANNED, "anyof-1990-string": HOSTILE["anyof-1990-string"]}
    for name, make in shapes.items():
        schema, text = make()
        data = _parse(text)

        def run(schema=schema, data=data):
            return evaluate(schema, data, budget=VALIDATION_BUDGET, max_depth=MAX_OUTPUT_DEPTH)

        steps = run().steps_used
        best, reference = interleaved_best(run)
        ratio = best / steps / reference
        assert ratio < RATIO_LIMIT, (name, ratio, RATIO_LIMIT)


def test_the_budget_allows_a_large_ordinary_answer():
    schema, _ = records_answer()
    out = {f"p{i}": f"value {i}" for i in range(26)}
    for j in range(4):
        out[f"list{j}"] = [{"id": k, "name": f"name {k}", "ok": k % 2 == 0} for k in range(2_000)]
    text = json.dumps(out)
    assert len(text) > 370_000
    assert check_output(build_validator(schema), text, MAX_TOKENS) == (out, [])
    assert steps_for(schema, text) < VALIDATION_BUDGET * 0.8


TYPED_ROW = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "ok": {"type": "boolean"},
    },
    "required": ["id", "name", "ok"],
}
PAIR_ROW = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


def rows_text(row: dict, count: int) -> str:
    if row is TYPED_ROW:
        return json.dumps({"rows": [{"id": k, "name": f"n{k}", "ok": True} for k in range(count)]})
    return json.dumps({"rows": [{"a": 1, "b": 2}] * count})


@pytest.mark.parametrize(
    ("row", "largest"), [(TYPED_ROW, 11_880), (PAIR_ROW, 14_814)], ids=["typed", "pairs"]
)
def test_the_largest_list_of_records_the_budget_accepts(row, largest):
    """The budget's reach on a plain answer: a list of small records, accepted up to this many
    and refused from one more. Each record costs its keyword checks and its share of the scan,
    in which an object is charged a step for every two keys."""
    validator = build_validator(
        {"type": "object", "properties": {"rows": {"type": "array", "items": row}}}
    )
    assert check_output(validator, rows_text(row, largest), MAX_TOKENS)[1] == []
    assert check_output(validator, rows_text(row, largest + 1), MAX_TOKENS) == TOO_LARGE


def test_the_budget_is_a_named_count_of_steps():
    assert isinstance(VALIDATION_BUDGET, int) and VALIDATION_BUDGET > 100_000


# ---- the parse


def test_the_collector_is_on_again_after_checking_and_off_stays_off():
    assert gc.isenabled()
    check_output(build_validator({"type": "object"}), fill("[]"), MAX_TOKENS)
    assert gc.isenabled()
    gc.disable()
    try:
        check_output(build_validator({"type": "object"}), fill("[]"), MAX_TOKENS)
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_parses_in_several_threads_leave_the_collector_on():
    errors = []

    def work():
        try:
            for _ in range(5):
                check_output(build_validator({"type": "object"}), fill("[1]"), MAX_TOKENS)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and gc.isenabled()


def test_checking_never_turns_the_collector_off(monkeypatch):
    """The collector is process-wide: checking many large answers at once must leave it on
    for the rest of the process all the time, not only once the checks are over."""
    changed: list[str] = []
    for name in ("disable", "enable", "set_threshold", "freeze", "unfreeze"):
        original = getattr(gc, name)

        def record(*args, _name=name, _original=original):
            changed.append(_name)
            return _original(*args)

        monkeypatch.setattr(gc, name, record)
    validator = build_validator({"type": "object"})
    answers = [fill("[]"), fill("0e0"), fill("[" * 29 + "1" + "]" * 29)]
    stop = threading.Event()
    samples: list[bool] = []
    errors: list[BaseException] = []

    def sample():
        while not stop.is_set():
            samples.append(gc.isenabled())
            time.sleep(0.0005)

    def work():
        try:
            for text in answers * 2:
                check_output(validator, text, MAX_TOKENS)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    sampler = threading.Thread(target=sample)
    sampler.start()
    workers = [threading.Thread(target=work) for _ in range(4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()
    stop.set()
    sampler.join()
    assert errors == [] and changed == []
    assert len(samples) > 20 and all(samples)


def test_a_number_run_inside_a_string_only_changes_the_parsing_route():
    text = json.dumps({"a": "1" * 100, "b": [1, 2.5, -3]})
    assert check_output(build_validator({"type": "object"}), text, MAX_TOKENS) == (
        {"a": "1" * 100, "b": [1, 2.5, -3]},
        [],
    )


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
    text = json.dumps({"a": list(range(1_000_000, 1_000_000 + 50_000))})
    fake.script = [result(text), result('{"a": [1]}')]
    out = await gw.call(req(alias="fix-cheap", output_schema=at_the_node_cap(), max_tokens=128_000))
    assert out.output == {"a": [1]} and len(fake.requests) == 2
    assert "too large for the schema" in fake.requests[1].messages[-1]["content"]
