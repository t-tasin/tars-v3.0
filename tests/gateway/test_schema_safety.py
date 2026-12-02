"""A caller's schema and a model's output are untrusted input to the gateway."""

import json
import time

import pytest
from pydantic import ValidationError

from tars.gateway.errors import InvalidRequest, SchemaValidationFailed
from tars.gateway.schema_check import (
    MAX_OUTPUT_BYTES,
    MAX_OUTPUT_DEPTH,
    MAX_SCHEMA_BYTES,
    MAX_SCHEMA_DEPTH,
    MAX_SCHEMA_NODES,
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


def test_the_gateway_never_imports_a_third_party_validator():
    """The gateway's own evaluator decides; the reference library is for tests only."""
    import subprocess
    import sys

    code = (
        "import sys, tars.gateway.service, tars.gateway.app; sys.exit('jsonschema' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.parametrize("name", ["http-ref", "https-ref", "file-ref", "dynamic-ref"])
async def test_a_remote_reference_is_never_looked_up(gw, fake, name):
    """Looking anything up (or connecting) fails the test through the directory-wide guard."""
    with pytest.raises(InvalidRequest):
        await gw.call(req(alias="fix-cheap", output_schema=REFUSED[name][0]))


@pytest.mark.parametrize("failure", [RecursionError, MemoryError, ValueError])
def test_any_failure_of_schema_checking_is_the_typed_error(monkeypatch, failure):
    def broken(node):
        raise failure("SECRET")

    monkeypatch.setattr("tars.gateway.schema_check.check_keyword_shapes", broken)
    with pytest.raises(InvalidRequest) as e:
        build_validator(TRIAGE_SCHEMA)
    assert e.value.reason == "output_schema_invalid" and "SECRET" not in repr(e.value.detail())


@pytest.mark.parametrize("failure", [RecursionError, MemoryError, KeyError])
def test_any_failure_of_output_checking_becomes_a_schema_failure(monkeypatch, failure):
    def broken(*args, **kwargs):
        raise failure("SECRET")

    monkeypatch.setattr("tars.gateway.schema_check.evaluate", broken)
    data, errors = check_output(build_validator({"type": "object"}), '{"a": 1}', 100)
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


def test_a_schema_at_the_caps_applies_to_an_output_within_the_budget_in_well_under_a_second():
    validator = build_validator(at_the_node_cap())
    count = 20  # each element is compared with every branch
    started = time.perf_counter()
    data, errors = check_output(validator, json.dumps({"a": list(range(count))}), 128_000)
    elapsed = time.perf_counter() - started
    assert errors == [] and data == {"a": list(range(count))}
    assert elapsed < 1.0


def test_an_output_beyond_the_budget_is_refused_as_too_large_quickly():
    validator = build_validator(at_the_node_cap())
    started = time.perf_counter()
    text = json.dumps({"a": list(range(1_000_000, 1_050_000))})  # just under the byte cap
    data, errors = check_output(validator, text, 128_000)
    assert (data, errors) == (None, ["output is too large for the schema"])
    assert time.perf_counter() - started < 0.5


def test_an_ordinary_schema_and_output_are_far_below_the_budget():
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


def test_data_keywords_at_their_caps_are_accepted_and_applied():
    schema = {
        "type": "object",
        "properties": {"a": {"enum": [f"v{i}" for i in range(100)]}, "b": {"const": "c" * 900}},
        "required": [f"r{i}" for i in range(200)],
    }
    out = {"a": "v99", "b": "c" * 900, **{f"r{i}": i for i in range(200)}}
    assert check_output(build_validator(schema), json.dumps(out), 8000) == (out, [])
    out["a"] = "v100"
    assert check_output(build_validator(schema), json.dumps(out), 8000)[1] == [
        "/a: enum constraint failed"
    ]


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
    count = 100
    started = time.perf_counter()
    data, errors = check_output(validator, json.dumps({"a": list(range(count))}), 128_000)
    # either validated or refused as too large for the schema, but never slow
    assert time.perf_counter() - started < 1.0
    assert (data is not None) != bool(errors)
    big = json.dumps({"a": list(range(1_000_000, 1_050_000))})  # just under the byte cap
    assert check_output(validator, big, 128_000) == (None, ["output is too large for the schema"])


def test_many_required_names_against_a_large_object_are_checked_within_the_budget():
    schema = {"type": "object", "required": [f"r{i}" for i in range(200)]}
    out = {f"r{i}": i for i in range(200)} | {f"k{i}": i for i in range(5000)}
    assert check_output(build_validator(schema), json.dumps(out), 128_000) == (out, [])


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


# ---- numbers: literal length and finiteness, in schemas and in outputs

LONG = int("3" + "1" * 2149)


@pytest.mark.parametrize(
    "schema",
    [
        {"multipleOf": LONG},
        {"minimum": 10**40},
        {"maximum": -(10**40)},
        {"enum": [1, 10**40]},
        {"const": {"a": [10**40]}},
        {"default": 10**40},
        {"examples": [[10**40]]},
    ],
    ids=["multipleOf", "minimum", "maximum", "enum", "const", "default", "examples"],
)
def test_a_schema_number_beyond_the_literal_limit_is_refused(schema):
    with pytest.raises(InvalidRequest) as e:
        build_validator(schema)
    assert e.value.reason == "schema_number_too_long"


def test_schema_numbers_at_the_literal_limit_are_accepted():
    assert build_validator({"multipleOf": 10**40 - 1, "enum": [-(10**40) + 1, 2.5e-308]})


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"]
)
@pytest.mark.parametrize(
    "make",
    [
        lambda b: {"const": b},
        lambda b: {"enum": [1, b]},
        lambda b: {"const": {"x": [b]}},
        lambda b: {"default": b},
        lambda b: {"minimum": b},
        lambda b: {"multipleOf": b},
    ],
    ids=["const", "enum", "nested", "default", "minimum", "multipleOf"],
)
def test_a_schema_number_that_is_not_finite_is_refused_in_process(bad, make):
    with pytest.raises(InvalidRequest) as e:
        build_validator(with_prop(make(bad)))
    assert e.value.reason in ("schema_number_not_finite", "output_schema_invalid")


@pytest.mark.parametrize(
    "value", [(1, 2), {1, 2}, b"x", object()], ids=["tuple", "set", "bytes", "object"]
)
def test_schema_data_that_is_not_json_is_refused(value):
    with pytest.raises(InvalidRequest):
        build_validator({"const": value})


@pytest.mark.parametrize(
    "literal",
    ["1" * 41, "-" + "1" * 41, "1." + "0" * 39, "1" * 30 + "e" + "1" * 10, "7" * 4300],
    ids=["int", "negative-int", "float", "exponent", "4300-digits"],
)
def test_an_output_number_beyond_the_literal_limit_is_a_schema_failure(literal):
    data, errors = check_output(build_validator({"type": "object"}), '{"a": ' + literal + "}", 4000)
    assert data is None and errors == ["output has a number that is too long"]


@pytest.mark.parametrize(
    "literal",
    ["1.7976931348623159e308", "-1.7976931348623159e308", "1e400000", "-1e999", "1E+400"],
    ids=["just-above-max", "just-below-min", "huge-exponent", "negative", "capital-e"],
)
def test_a_valid_number_beyond_the_double_range_has_its_own_refusal(literal):
    data, errors = check_output(build_validator({"type": "object"}), '{"n": ' + literal + "}", 1000)
    assert data is None and errors == ["output has a number out of range"]


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "01", "+1"])
def test_number_spellings_json_does_not_allow_are_still_not_valid_json(literal):
    data, errors = check_output(build_validator({"type": "object"}), '{"n": ' + literal + "}", 1000)
    assert data is None and errors == ["output is not valid JSON"]


def test_a_number_too_small_for_a_double_is_read_as_zero():
    """The documented reading: a number is judged as the double the caller receives."""
    schema = {"type": "object", "properties": {"n": {"exclusiveMinimum": 0}}}
    assert check_output(build_validator({"type": "object"}), '{"n": 1e-99999}', 1000) == (
        {"n": 0.0},
        [],
    )
    assert check_output(build_validator(schema), '{"n": 1e-99999}', 1000)[1] == [
        "/n: exclusiveMinimum constraint failed"
    ]


async def test_an_out_of_range_first_output_gets_the_single_retry(gw, fake):
    fake.script = [result('{"a": 1e400}'), result('{"a": 1}')]
    out = await gw.call(req(alias="fix-cheap", output_schema={"type": "object"}))
    assert out.output == {"a": 1} and len(fake.requests) == 2
    assert "output has a number out of range" in fake.requests[1].messages[-1]["content"]


def test_output_numbers_at_the_literal_limit_are_accepted():
    nines = "9" * 40
    text = '{"a": ' + nines + ', "b": -' + nines + ', "c": 1.2345678901234567e-300}'
    assert check_output(build_validator({"type": "object"}), text, 1000)[0] == {
        "a": int("9" * 40),
        "b": -int("9" * 40),
        "c": 1.2345678901234567e-300,
    }


def test_the_long_integer_case_ends_quickly_on_both_sides():
    divisors = [{"multipleOf": LONG + i} for i in range(27)]
    schema = {"type": "object", "properties": {"a": {"items": {"not": {"anyOf": divisors}}}}}
    with pytest.raises(InvalidRequest):
        build_validator(schema)
    text = json.dumps({"a": [int("7" * 4300)] * 100})  # 2 MB of them is beyond the byte cap
    started = time.perf_counter()
    data, errors = check_output(build_validator({"type": "object"}), text, MAX_TOKENS)
    assert errors == ["output has a number that is too long"]
    assert time.perf_counter() - started < 0.1  # was 1.35 s


def test_an_output_beyond_the_absolute_byte_cap_is_refused_whatever_the_token_budget():
    text = json.dumps({"a": "x" * MAX_OUTPUT_BYTES})
    assert check_output(build_validator({"type": "object"}), text, MAX_TOKENS) == (
        None,
        ["output is too long"],
    )
    fits = json.dumps({"a": "x" * (MAX_OUTPUT_BYTES - 20)})
    assert check_output(build_validator({"type": "object"}), fits, MAX_TOKENS)[0] is not None


@pytest.mark.parametrize(
    "schema_text",
    ['{"const": NaN}', '{"enum": [Infinity]}', '{"properties": {"a": {"minimum": -Infinity}}}',
     '{"multipleOf": ' + "1" * 41 + "}"],
    ids=["nan", "inf", "-inf", "long-integer"],
)  # fmt: skip
def test_the_request_parser_refuses_schema_numbers_the_gateway_cannot_use(schema_text):
    from pydantic import ValidationError

    from tars.gateway.schemas import GatewayRequest

    body = json.dumps(
        {
            "purpose": "core.smoke",
            "alias": "fix-cheap",
            "messages": [{"role": "user", "content": "hi"}],
            "max_cost_usd": "1",
            "max_tokens": 10,
            "output_schema": "SCHEMA",
        }
    ).replace('"SCHEMA"', schema_text)
    with pytest.raises(ValidationError):
        GatewayRequest.model_validate_json(body)


def test_a_float_in_a_schema_is_limited_by_value_not_by_the_length_of_its_literal():
    """The request parser converts a schema's numbers before any check sees the text, so a
    long float literal is accepted as the double it rounds to; integers are held to 40
    digits by value, and a float must be finite."""
    from tars.gateway.schemas import GatewayRequest

    def schema_of(literal: str) -> dict:
        body = json.dumps(
            {
                "purpose": "core.smoke",
                "alias": "fix-cheap",
                "messages": [{"role": "user", "content": "hi"}],
                "max_cost_usd": "1",
                "max_tokens": 10,
                "output_schema": "SCHEMA",
            }
        ).replace('"SCHEMA"', '{"const": ' + literal + "}")
        return GatewayRequest.model_validate_json(body).output_schema

    schema = schema_of("1." + "1" * 1000)
    assert schema == {"const": 1.1111111111111112} and build_validator(schema)
    with pytest.raises(ValidationError):
        schema_of("1" * 41)
