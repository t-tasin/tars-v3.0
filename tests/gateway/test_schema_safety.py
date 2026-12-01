"""A caller's schema and a model's output are untrusted input to the gateway."""

import json
import time

import pytest
from pydantic import ValidationError

from tars.gateway.errors import InvalidRequest, SchemaValidationFailed
from tars.gateway.schema_check import (
    MAX_OUTPUT_DEPTH,
    MAX_SCHEMA_BYTES,
    MAX_SCHEMA_DEPTH,
    MAX_SCHEMA_NODES,
    MAX_VALIDATION_WORK,
    build_validator,
    check_output,
)
from tars.gateway.schemas import MAX_TOKENS
from tests.gateway.helpers import TRIAGE_SCHEMA, all_calls, req, reservations, result


def with_prop(sub: dict) -> dict:
    return {"type": "object", "properties": {"a": sub}}


def nested(depth: int) -> dict:
    schema: dict = {"type": "string"}
    for _ in range(depth):
        schema = {"type": "array", "items": schema}
    return schema


def in_every_position(sub: dict) -> dict[str, dict]:
    """The same subschema placed in each position where a subschema may appear."""
    return {
        "top": dict(sub),
        "items": {"items": sub},
        "additionalProperties": {"additionalProperties": sub},
        "contains": {"contains": sub},
        "not": {"not": sub},
        "if": {"if": sub},
        "then": {"then": sub},
        "else": {"else": sub},
        "allOf": {"allOf": [{"type": "object"}, sub]},
        "anyOf": {"anyOf": [sub]},
        "oneOf": {"oneOf": [sub]},
        "prefixItems": {"prefixItems": [sub]},
        "properties": {"properties": {"a": sub}},
        "deep": {"properties": {"a": {"items": {"anyOf": [{"allOf": [sub]}]}}}},
    }


EXPONENTIAL = {
    "$defs": {
        f"d{i}": {"allOf": [{"$ref": f"#/$defs/d{i + 1}"}, {"$ref": f"#/$defs/d{i + 1}"}]}
        for i in range(30)
    },
    "$ref": "#/$defs/d0",
}


REFUSED = {
    "http-ref": (with_prop({"$ref": "http://127.0.0.1:9/x.json"}), "schema_keyword_$ref"),
    "https-ref": (with_prop({"$ref": "https://example.invalid/x.json"}), "schema_keyword_$ref"),
    "file-ref": (with_prop({"$ref": "file:///etc/hosts"}), "schema_keyword_$ref"),
    "relative-ref": (with_prop({"$ref": "other.json"}), "schema_keyword_$ref"),
    "non-string-ref": (with_prop({"$ref": 5}), "schema_keyword_$ref"),
    "local-ref": (
        {"properties": {"a": {"$ref": "#/properties/b"}, "b": {}}},
        "schema_keyword_$ref",
    ),
    "defs": ({"$defs": {"a": {"type": "string"}}}, "schema_keyword_$defs"),
    "unique-items": (
        {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
        "schema_keyword_uniqueItems",
    ),
    "ref-into-default": (
        {"default": {"pattern": "(a+)+$"}, "properties": {"a": {"$ref": "#/default"}}},
        "schema_keyword_$ref",
    ),
    "exponential-expansion": (EXPONENTIAL, "schema_keyword_$defs"),
    "dynamic-ref": (with_prop({"$dynamicRef": "http://x/y"}), "schema_keyword_$dynamicRef"),
    "recursive-ref": (with_prop({"$recursiveRef": "http://x/y"}), "schema_keyword_$recursiveRef"),
    "id": ({"$id": "http://example.invalid/s", "type": "object"}, "schema_keyword_$id"),
    "nested-id": (with_prop({"$id": "file:///tmp/", "type": "string"}), "schema_keyword_$id"),
    "pattern": (with_prop({"type": "string", "pattern": "^(a+)+$"}), "schema_keyword_pattern"),
    "pattern-properties": (
        {"type": "object", "patternProperties": {"^(a+)+$": {}}},
        "schema_keyword_patternProperties",
    ),
    "property-names-pattern": (
        {"type": "object", "propertyNames": {"pattern": "^(a+)+$"}},
        "schema_keyword_propertyNames",
    ),
    "pattern-in-combinator": (
        with_prop({"anyOf": [{"type": "integer"}, {"pattern": "(a|aa)+$"}]}),
        "schema_keyword_pattern",
    ),
    "format": (with_prop({"type": "string", "format": "regex"}), "schema_keyword_format"),
    "too-deep": (nested(MAX_SCHEMA_DEPTH + 1), "schema_too_deep"),
    "far-too-deep": (nested(150), "schema_too_deep"),
    "too-many-nodes": (
        {"properties": {f"p{i}": {"type": "string"} for i in range(MAX_SCHEMA_NODES + 1)}},
        "schema_too_many_nodes",
    ),
    "too-large": ({"description": "d" * (MAX_SCHEMA_BYTES + 1)}, "schema_too_large"),
    "large-enum": ({"enum": ["e" * 1000] * 100}, "schema_too_large"),
    "not-a-schema": ({"type": "no-such-type"}, "output_schema_invalid"),
    "list-items": ({"items": [{"type": "string"}]}, "schema_shape"),
    "list-where-map": ({"properties": [{"type": "string"}]}, "schema_shape"),
    "string-where-schema": ({"not": "string"}, "schema_shape"),
    "empty-allof": ({"allOf": []}, "schema_shape"),
    "other-draft": (
        {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object"},
        "schema_draft_not_supported",
    ),
    "enum-101": (with_prop({"enum": list(range(101))}), "schema_enum_too_large"),
    "enum-entry-1kib": (with_prop({"enum": ["e" * 1100]}), "schema_data_too_large"),
    "enum-object-entry": (with_prop({"enum": [{"k": "v" * 1100}]}), "schema_data_too_large"),
    "const-1kib": (with_prop({"const": "c" * 1100}), "schema_data_too_large"),
    "required-201": (
        {"type": "object", "required": [f"r{i}" for i in range(201)]},
        "schema_required_too_long",
    ),
    "unknown": (with_prop({"x-custom": 1}), "schema_keyword_x-custom"),
    "unknown-odd-name": (with_prop({"bad keyword/\u00e9": 1}), "schema_keyword_?"),
}
UNVISITED = [
    "dependentSchemas", "dependencies", "contentSchema", "unevaluatedProperties",
    "unevaluatedItems", "additionalItems", "definitions", "$anchor", "$dynamicAnchor",
    "$vocabulary", "dependentRequired", "contentEncoding", "minContains", "if-pattern",
]  # fmt: skip
REFUSED.update(
    {
        f"unsupported-{k}": (with_prop({k: {"pattern": "x"}}), f"schema_keyword_{k}")
        for k in UNVISITED
    }
)


@pytest.mark.parametrize("name", REFUSED)
async def test_an_unsafe_schema_is_refused_before_anything_is_reserved_or_called(
    gw, fake, gw_db, name
):
    schema, reason = REFUSED[name]
    started = time.perf_counter()
    with pytest.raises(InvalidRequest) as e:
        await gw.call(req(alias="fix-cheap", output_schema=schema))
    assert e.value.reason == reason
    assert time.perf_counter() - started < 0.05
    assert fake.requests == [] and await reservations(gw_db) == [] and await all_calls(gw_db) == []


@pytest.mark.parametrize("position", list(in_every_position({})))
@pytest.mark.parametrize("keyword", ["pattern", "patternProperties", "format", "propertyNames"])
def test_a_forbidden_keyword_is_refused_in_every_position(position, keyword):
    schema = in_every_position({keyword: {} if keyword != "pattern" else "^(a+)+$"})[position]
    with pytest.raises(InvalidRequest) as e:
        build_validator(schema)
    assert e.value.reason == f"schema_keyword_{keyword}"


@pytest.mark.parametrize("position", list(in_every_position({})))
def test_every_position_accepts_plain_subschemas(position):
    sub = {"type": "string", "minLength": 1, "description": "d", "enum": ["a", "b"]}
    assert build_validator(in_every_position(sub)[position]) is not None


@pytest.mark.parametrize("name", ["pattern", "format", "$ref", "$id", "patternProperties"])
def test_a_property_named_like_a_keyword_is_a_name_not_a_keyword(name):
    schema = {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
    validator = build_validator(schema)
    assert check_output(validator, json.dumps({name: "x"}), 100)[0] == {name: "x"}


def test_the_2020_12_schema_uri_is_accepted():
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"}
    assert build_validator(schema) is not None


def test_the_draft_is_always_2020_12():
    import jsonschema

    assert isinstance(
        build_validator({"type": "object"}).validator, jsonschema.Draft202012Validator
    )


@pytest.mark.parametrize("name", ["http-ref", "https-ref", "file-ref", "dynamic-ref"])
async def test_a_remote_reference_is_never_looked_up(gw, fake, name):
    """Looking anything up (or connecting) fails the test through the directory-wide guard."""
    with pytest.raises(InvalidRequest):
        await gw.call(req(alias="fix-cheap", output_schema=REFUSED[name][0]))


def test_the_registry_could_retrieve_nothing_even_if_a_reference_got_through():
    """Defence in depth: the up-front check refuses references, and the registry would too."""
    import jsonschema

    from tars.gateway.schema_check import _REGISTRY

    validator = jsonschema.Draft202012Validator(
        {"properties": {"a": {"$ref": "http://127.0.0.1:9/x.json"}}}, registry=_REGISTRY
    )
    with pytest.raises(Exception, match="127.0.0.1"):
        list(validator.iter_errors({"a": 1}))


@pytest.mark.parametrize("failure", [RecursionError, MemoryError, ValueError])
def test_any_failure_of_schema_checking_is_the_typed_error(monkeypatch, failure):
    import jsonschema

    def broken(schema):
        raise failure("SECRET")

    monkeypatch.setattr(jsonschema.Draft202012Validator, "check_schema", staticmethod(broken))
    with pytest.raises(InvalidRequest) as e:
        build_validator(TRIAGE_SCHEMA)
    assert e.value.reason == "output_schema_invalid" and "SECRET" not in repr(e.value.detail())


@pytest.mark.parametrize("failure", [RecursionError, MemoryError, KeyError])
def test_any_failure_of_output_checking_becomes_a_schema_failure(failure):
    class Broken:
        def iter_errors(self, data):
            raise failure("SECRET")

    data, errors = check_output(Broken(), '{"a": 1}', 100)
    assert data is None and errors == ["the schema could not be applied"]


def test_output_longer_than_its_token_budget_is_refused_unparsed():
    text = '{"category":"' + "x" * 5000 + '"}'
    assert check_output(build_validator(TRIAGE_SCHEMA), text, 10)[1] == ["output is too long"]
    assert check_output(build_validator({"type": "object"}), text, 1000)[0] is not None


def test_output_nested_beyond_the_limit_is_refused_without_recursion():
    deep = '{"a":' + "[" * 100_000 + "]" * 100_000 + "}"
    data, errors = check_output(build_validator({"type": "object"}), deep, MAX_TOKENS)
    assert data is None and errors == ["output is nested too deeply"]
    ok = '{"a":' + "[" * (MAX_OUTPUT_DEPTH - 2) + "]" * (MAX_OUTPUT_DEPTH - 2) + "}"
    assert check_output(build_validator({"type": "object"}), ok, 1000)[0] is not None


def test_brackets_inside_strings_do_not_count_as_nesting():
    text = '{"a":"' + "[" * 500 + '\\"' + "{" * 500 + '"}'
    assert check_output(build_validator({"type": "object"}), text, 1000)[0] is not None


async def test_deep_model_output_is_a_typed_schema_failure_and_is_settled(gw, fake, gw_db):
    fake.script = [result('{"a":' + "[" * 5000 + "]" * 5000 + "}")] * 2
    with pytest.raises(SchemaValidationFailed) as e:
        await gw.call(req(alias="fix-cheap", output_schema={"type": "object"}, max_tokens=5000))
    assert e.value.errors == ["output is nested too deeply"]
    assert [r[1] for r in await reservations(gw_db)] == ["settled", "settled"]


@pytest.mark.parametrize("bad", [0, -1, MAX_TOKENS + 1])
def test_max_tokens_is_between_one_and_the_maximum(bad):
    with pytest.raises(ValidationError):
        req(max_tokens=bad)
    assert req(max_tokens=MAX_TOKENS).max_tokens == MAX_TOKENS


HIDDEN = {"pattern": "^(a+)+$", "$ref": "http://127.0.0.1:9/x", "uniqueItems": True}


def test_a_forbidden_keyword_hidden_in_data_is_inert():
    """`default`, `examples`, `enum` and `const` are data: nothing can refer to them, so the
    validator never reads a keyword out of them."""
    schema = {
        "type": "object",
        "default": HIDDEN,
        "examples": [HIDDEN],
        "properties": {"a": {"enum": [HIDDEN, 1]}, "b": {"const": HIDDEN}},
    }
    validator = build_validator(schema)
    started = time.perf_counter()
    ok = json.dumps({"a": HIDDEN, "b": HIDDEN})
    assert check_output(validator, ok, 1000)[0] == {"a": HIDDEN, "b": HIDDEN}
    bad = json.dumps({"a": {**HIDDEN, "pattern": "a" * 40 + "!"}})
    assert check_output(validator, bad, 1000)[0] is None
    assert time.perf_counter() - started < 0.5


def at_the_node_cap() -> dict:
    """A schema with as many nodes as allowed, in the shape that costs the most to apply:
    every element of an array is tried against a long list of failing branches."""
    branches = [{"const": 10**6 + i} for i in range(MAX_SCHEMA_NODES - 6)]
    items = {"anyOf": [*branches, {"type": "integer"}]}
    return {"type": "object", "properties": {"a": {"type": "array", "items": items}}}


def test_a_schema_at_the_caps_applies_to_an_output_at_the_work_cap_in_well_under_a_second():
    validator = build_validator(at_the_node_cap())
    assert validator.nodes >= MAX_SCHEMA_NODES - 4
    count = MAX_VALIDATION_WORK // validator.nodes - 3  # as many values as the work cap allows
    started = time.perf_counter()
    data, errors = check_output(validator, json.dumps({"a": list(range(count))}), 128_000)
    elapsed = time.perf_counter() - started
    assert errors == [] and data == {"a": list(range(count))}
    assert elapsed < 1.0


def test_an_output_beyond_the_work_cap_is_refused_before_validation():
    validator = build_validator(at_the_node_cap())
    started = time.perf_counter()
    data, errors = check_output(validator, json.dumps({"a": list(range(100_000))}), 128_000)
    assert (data, errors) == (None, ["output is too large for the schema"])
    assert time.perf_counter() - started < 0.5


def test_an_ordinary_schema_and_output_are_far_below_the_work_cap():
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
                    "required": ["name"],
                },
            }
        },
    }
    out = json.dumps({"items": [{"name": f"n{i}", "n": i} for i in range(500)]})
    assert check_output(build_validator(schema), out, 8000)[0] is not None


def test_data_keywords_at_their_caps_are_accepted_and_weigh_into_the_estimate():
    schema = {
        "type": "object",
        "properties": {"a": {"enum": [f"v{i}" for i in range(100)]}, "b": {"const": "c" * 900}},
        "required": [f"r{i}" for i in range(200)],
    }
    plain = {"type": "object", "properties": {"a": {}, "b": {}}}
    assert build_validator(schema).nodes == build_validator(plain).nodes + 100 + 1 + 200


def test_a_schema_with_every_data_cap_met_applies_to_an_output_at_its_cap_quickly():
    # 40 branches of 100 entries: as many as the 64 KiB schema size allows
    branches = [{"enum": [f"v{i}-{j}" for j in range(100)]} for i in range(40)]
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "array", "items": {"anyOf": [*branches, {"type": "integer"}]}}
        },
        "required": [f"r{i}" for i in range(200)],
    }
    validator = build_validator(schema)
    count = max(MAX_VALIDATION_WORK // validator.nodes - 3, 0)
    started = time.perf_counter()
    data, errors = check_output(validator, json.dumps({"a": list(range(count))}), 128_000)
    # either validated or refused as too large for the schema, but never slow
    assert time.perf_counter() - started < 1.0
    assert (data is not None) != bool(errors)
    big = json.dumps({"a": list(range(100_000))})
    assert check_output(validator, big, 128_000) == (None, ["output is too large for the schema"])


def test_the_weight_of_each_allow_listed_keyword():
    """One unit per subschema (so `properties`, `prefixItems`, `allOf`, `anyOf`, `oneOf`,
    `items` and the rest count by their children), plus one per `enum` entry, one per
    `const` and one per `required` name; plain keywords add nothing."""
    assert build_validator({"type": "string", "minLength": 1, "title": "t"}).nodes == 1
    assert build_validator({"enum": [1, 2, 3]}).nodes == 1 + 3
    assert build_validator({"const": 1}).nodes == 1 + 1
    assert build_validator({"required": ["a", "b"]}).nodes == 1 + 2
    assert build_validator({"properties": {"a": {}, "b": {}}}).nodes == 1 + 2
    assert build_validator({"anyOf": [{}, {}, {}]}).nodes == 1 + 3
    assert build_validator({"prefixItems": [{}, {}], "items": {}}).nodes == 1 + 2 + 1


def test_a_schema_whose_weight_is_mostly_required_names_is_refused_past_the_work_limit():
    schema = {"type": "object", "required": [f"r{i}" for i in range(200)]}
    validator = build_validator(schema)
    assert validator.nodes == 201
    values = MAX_VALIDATION_WORK // validator.nodes + 1
    out = json.dumps({f"k{i}": i for i in range(values)})
    assert check_output(validator, out, 128_000) == (None, ["output is too large for the schema"])


# ---- outputs that validate but could not be returned


@pytest.mark.parametrize(
    "text",
    [
        '{"a": "\\ud800"}',
        '{"a": "x\\udfffy"}',
        '{"a": 1e999}',
        '{"a": -1e999}',
        '{"a": [1, 2e400]}',
        '{"a": NaN}',
        '{"a": Infinity}',
    ],
    ids=["high-surrogate", "low-surrogate", "huge", "negative-huge", "nested-huge", "nan", "inf"],
)
def test_an_output_that_cannot_be_rendered_as_strict_json_is_invalid(text):
    validator = build_validator({"type": "object"})
    data, errors = check_output(validator, text, 1000)
    assert data is None and errors


def test_an_output_with_ordinary_numbers_and_text_is_still_accepted():
    validator = build_validator({"type": "object"})
    text = '{"a": 1.5e10, "b": "caf\\u00e9 \\ud83d\\ude00", "c": -0.0}'
    assert check_output(validator, text, 1000)[0] is not None


async def test_an_unreturnable_first_output_gets_the_single_retry(gw, fake):
    fake.script = [result('{"a": 1e999}'), result('{"a": 1}')]
    out = await gw.call(req(alias="fix-cheap", output_schema={"type": "object"}))
    assert out.output == {"a": 1} and len(fake.requests) == 2


async def test_plain_text_with_a_lone_surrogate_is_returned_renderable(gw, fake):
    fake.script = [result("ok \ud800 done")]
    out = await gw.call(req(alias="fix-cheap"))
    out.model_dump_json().encode("utf-8")  # does not raise
    assert out.text is not None and "ok" in out.text and "\ud800" not in out.text
