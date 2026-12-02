"""Checking a caller's schema is bounded before the schema's size is known.

A request body may be up to 8 MiB, and the schema in it is caller data of any shape. Every
check that walks the schema (the request model's number check and `build_validator`) counts
the JSON values it is about to visit, and the string characters it has seen, against caps
derived from `MAX_SCHEMA_BYTES`, and stops as soon as either is passed. List lengths are
compared with their caps before a list is read. The tests count values and allocations, not
time, so they do not depend on the machine.
"""

import json
import tracemalloc

import pytest

from tars.gateway import schema_check
from tars.gateway.errors import InvalidRequest
from tars.gateway.schema_check import (
    MAX_SCHEMA_BYTES,
    MAX_SCHEMA_VALUES,
    SchemaMeter,
    build_validator,
    check_schema_data,
)
from tars.gateway.schema_eval import SchemaShapeError, check_keyword_shapes
from tars.gateway.schemas import GatewayRequest

MiB = 1024 * 1024
SIZES = [1, 2, 4, 8]

# The shapes that were costly to refuse: lists of the smallest values that fill a body.
SHAPES = {
    "examples-of-empty-objects": ('{"examples":[', "{}", "]}", "schema_too_large"),
    "enum-of-zeros": ('{"enum":[', "0", "]}", "schema_enum_too_large"),
    "examples-of-floats": ('{"examples":[', "1.5", "]}", "schema_too_large"),
    "required-of-one-name": ('{"required":[', '"a"', "]}", "schema_required_too_long"),
}

HEAD = (
    '{"purpose":"p","alias":"a","messages":[{"role":"user","content":"x"}],'
    '"max_cost_usd":"1","max_tokens":100,"output_schema":'
)


def schema_text(name: str, mib: int) -> str:
    prefix, unit, suffix, _ = SHAPES[name]
    room = mib * MiB - len(HEAD) - 1 - len(prefix) - len(suffix)
    return prefix + ",".join([unit] * (room // (len(unit) + 1))) + suffix


def body(name: str, mib: int) -> bytes:
    out = (HEAD + schema_text(name, mib) + "}").encode()
    assert len(out) <= mib * MiB
    return out


class Recording(SchemaMeter):
    """A meter that remembers every instance, to read the count after a refusal."""

    made: list["Recording"] = []

    def __init__(self) -> None:
        super().__init__()
        Recording.made.append(self)


@pytest.fixture
def recording(monkeypatch):
    Recording.made = []
    monkeypatch.setattr(schema_check, "SchemaMeter", Recording)
    return Recording.made


def test_the_value_cap_is_what_an_accepted_schema_can_hold():
    """A value written out takes at least one character, an array or object two, and every
    value after the first in an array or object needs a separator, so a text of `n` bytes
    holds at most `(n + 1) // 2` values; an accepted schema never reaches the cap."""
    assert MAX_SCHEMA_VALUES == (MAX_SCHEMA_BYTES + 1) // 2


@pytest.mark.parametrize("mib", SIZES)
@pytest.mark.parametrize("name", SHAPES)
def test_the_data_check_stops_at_the_value_cap(name, mib):
    schema = json.loads(schema_text(name, mib))
    meter = SchemaMeter()
    tracemalloc.start()
    try:
        with pytest.raises(InvalidRequest) as e:
            check_schema_data(schema, meter)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert e.value.reason == "schema_too_large"
    assert meter.values <= MAX_SCHEMA_VALUES
    assert peak < 64 * 1024  # nothing is copied from a list it will not visit


@pytest.mark.parametrize("mib", SIZES)
@pytest.mark.parametrize("name", SHAPES)
def test_building_a_validator_stops_at_a_cap_before_walking_the_data(name, mib, recording):
    schema = json.loads(schema_text(name, mib))
    tracemalloc.start()
    try:
        with pytest.raises(InvalidRequest) as e:
            build_validator(schema)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert e.value.reason == SHAPES[name][3]
    (meter,) = recording
    assert meter.values <= MAX_SCHEMA_VALUES
    assert peak < 64 * 1024


@pytest.mark.parametrize("mib", SIZES)
@pytest.mark.parametrize("name", SHAPES)
def test_reading_the_request_stops_at_the_value_cap(name, mib, recording):
    """The request model refuses a schema with more values than any accepted schema holds,
    as too large, after visiting at most the cap."""
    with pytest.raises(InvalidRequest) as e:
        GatewayRequest.model_validate_json(body(name, mib))
    assert e.value.reason == "schema_too_large"
    (meter,) = recording
    assert meter.values <= MAX_SCHEMA_VALUES


class CountingList(list):
    """A list that counts how often it is iterated."""

    iterations = 0

    def __iter__(self):
        CountingList.iterations += 1
        return super().__iter__()


@pytest.mark.parametrize(
    "keyword, entries, reason",
    [
        ("required", [f"r{i}" for i in range(201)], "schema_required_too_long"),
        ("enum", list(range(101)), "schema_enum_too_large"),
    ],
)
def test_a_list_longer_than_its_cap_is_refused_before_it_is_read(
    keyword, entries, reason, recording
):
    schema = {keyword: CountingList(entries)}
    CountingList.iterations = 0
    with pytest.raises(InvalidRequest) as e:
        build_validator(schema)
    assert e.value.reason == reason
    (meter,) = recording
    assert meter.values <= 2  # the schema object and the list, not its entries
    assert CountingList.iterations == 0


def test_a_type_list_longer_than_the_names_that_exist_is_refused_before_it_is_read():
    names = CountingList(["string"] * 8)
    CountingList.iterations = 0
    with pytest.raises(SchemaShapeError):
        check_keyword_shapes({"type": names})
    assert CountingList.iterations == 0


def test_strings_beyond_the_byte_cap_are_refused_before_the_schema_is_written_out(
    recording, monkeypatch
):
    def no_dumps(*args, **kwargs):  # pragma: no cover - reached only if the cap is missing
        raise AssertionError("serialised before the cap")

    monkeypatch.setattr(schema_check.json, "dumps", no_dumps)
    for schema in (
        {"description": "d" * (MAX_SCHEMA_BYTES + 1)},
        {"properties": {"k" * (MAX_SCHEMA_BYTES + 1): True}},
        {"default": {"k" * (MAX_SCHEMA_BYTES // 2): ["v" * (MAX_SCHEMA_BYTES // 2 + 1)]}},
    ):
        with pytest.raises(InvalidRequest) as e:
            build_validator(schema)
        assert e.value.reason == "schema_too_large"


# ---- the caps never refuse a schema the byte cap accepts


def chains(total_bytes: int, depth: int = 100) -> tuple[dict, int]:
    """`{"default": [[[...[0]...]], ...], "description": "..."}`, written out to exactly
    `total_bytes`: arrays nested `depth` deep around a zero, about two bytes per value, the
    fewest bytes per value that JSON allows. Also returns its number of values."""
    chain: list | int = 0
    for _ in range(depth):
        chain = [chain]
    unit = len(json.dumps(chain)) + 2
    count = (total_bytes - 40) // unit
    schema = {"default": [chain] * count, "description": ""}
    pad = total_bytes - len(json.dumps(schema).encode())
    schema["description"] = "d" * pad
    assert len(json.dumps(schema, ensure_ascii=False).encode()) == total_bytes
    values = 1 + 1 + count * (depth + 1) + 1  # the object, the list, the chains, the string
    return schema, values


def test_the_densest_schema_at_the_byte_cap_is_accepted_in_process_and_over_http(recording):
    schema, values = chains(MAX_SCHEMA_BYTES)
    assert values > MAX_SCHEMA_VALUES * 0.99  # as close to the value cap as JSON allows
    assert build_validator(schema) is not None
    request_body = (HEAD + json.dumps(schema) + "}").encode()
    assert GatewayRequest.model_validate_json(request_body).output_schema == schema
    assert all(m.values <= MAX_SCHEMA_VALUES for m in recording)


def test_one_byte_more_is_refused_by_the_byte_cap_not_the_value_cap(recording):
    schema, _ = chains(MAX_SCHEMA_BYTES + 1)
    with pytest.raises(InvalidRequest) as e:
        build_validator(schema)
    assert e.value.reason == "schema_too_large"
    (meter,) = recording
    assert meter.values <= MAX_SCHEMA_VALUES and meter.chars <= MAX_SCHEMA_BYTES


def test_the_largest_accepted_schemas_are_still_accepted():
    """A schema at the node cap and one with every data cap met (the largest the other
    tests build) stay accepted, both in process and through the request model."""
    branches = [{"const": 10**6 + i} for i in range(schema_check.MAX_SCHEMA_NODES - 6)]
    items = {"anyOf": [*branches, {"type": "integer"}]}
    at_node_cap = {"type": "object", "properties": {"a": {"type": "array", "items": items}}}
    data_caps = {
        "type": "object",
        "properties": {
            "a": {
                "type": "array",
                "items": {
                    "anyOf": [
                        *[{"enum": [f"v{i}-{j}" for j in range(100)]} for i in range(40)],
                        {"type": "integer"},
                    ]
                },
            }
        },
        "required": [f"r{i}" for i in range(200)],
    }
    for schema in (at_node_cap, data_caps):
        assert build_validator(schema) is not None
        request_body = (HEAD + json.dumps(schema) + "}").encode()
        assert GatewayRequest.model_validate_json(request_body).output_schema == schema
