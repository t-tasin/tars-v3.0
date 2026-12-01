"""The metered evaluator: what each allowed keyword means, how its work is counted, and that
nothing from the instance or the schema text reaches a failure."""

import json
import threading

import pytest

from tars.gateway.schema_eval import (
    BUDGET_EXCEEDED,
    MAX_FAILURES,
    NOT_JSON,
    Failure,
    SchemaShapeError,
    check_keyword_shapes,
    evaluate,
)

BIG = 10**9


def ok(schema, text: str) -> bool:
    return evaluate(schema, json.loads(text), budget=BIG).valid


CASES = [
    # boolean schemas
    (True, "1", True),
    (False, "1", False),
    ({}, "[1]", True),
    # type
    ({"type": "null"}, "null", True),
    ({"type": "null"}, "0", False),
    ({"type": "boolean"}, "true", True),
    ({"type": "boolean"}, "0", False),
    ({"type": "number"}, "true", False),  # a boolean is never a number
    ({"type": "integer"}, "true", False),
    ({"type": "number"}, "1", True),
    ({"type": "number"}, "1.5", True),
    ({"type": "number"}, '"1"', False),
    ({"type": "integer"}, "1", True),
    ({"type": "integer"}, "1.0", True),  # a zero fraction counts as an integer
    ({"type": "integer"}, "1e2", True),
    ({"type": "integer"}, "1e300", True),
    ({"type": "integer"}, "1.5", False),
    ({"type": "string"}, '"x"', True),
    ({"type": "string"}, "null", False),
    ({"type": "array"}, "[]", True),
    ({"type": "array"}, "{}", False),
    ({"type": "object"}, "{}", True),
    ({"type": "object"}, "[]", False),
    ({"type": ["string", "null"]}, "null", True),
    ({"type": ["string", "null"]}, "1", False),
    ({"type": ["integer", "string"]}, "2.0", True),
    # enum and const: JSON equality
    ({"enum": [1, "a", None]}, "1.0", True),
    ({"enum": [1, "a", None]}, "null", True),
    ({"enum": [1]}, "true", False),  # booleans never equal numbers
    ({"enum": [True]}, "1", False),
    ({"enum": [0]}, "false", False),
    ({"enum": [False]}, "0", False),
    ({"enum": [None]}, "false", False),
    ({"enum": [[1, 2]]}, "[1, 2.0]", True),
    ({"enum": [[1, 2]]}, "[2, 1]", False),
    ({"enum": [[1, 2]]}, "[1, 2, 3]", False),
    ({"enum": [{"a": 1, "b": [1]}]}, '{"b": [1.0], "a": 1}', True),
    ({"enum": [{"a": 1}]}, '{"a": 1, "b": 2}', False),
    ({"enum": [{"a": 1}]}, '{"b": 1}', False),
    ({"enum": []}, "1", False),
    ({"const": 0.1}, "0.1", True),
    ({"const": 0.1}, "0.10", True),
    ({"const": 1e20}, "100000000000000000000", True),
    ({"const": 10**30}, "1e30", True),  # 1e30 is read as the decimal it spells
    ({"const": 2**60 + 1}, str(2**60), False),
    ({"const": {"x": [True]}}, '{"x": [true]}', True),
    ({"const": {"x": [True]}}, '{"x": [1]}', False),
    ({"const": "é"}, '"\\u00e9"', True),
    ({"const": "é"}, '"\\u00e9"', False),  # code points, not normalised text
    ({"const": None}, "null", True),
    # required, properties, additionalProperties
    ({"required": ["a"]}, '{"a": 1}', True),
    ({"required": ["a", "b"]}, '{"a": 1}', False),
    ({"required": []}, "{}", True),
    ({"required": ["a"]}, "[1]", True),  # applies to objects only
    ({"properties": {"a": {"type": "string"}}}, '{"a": 1}', False),
    ({"properties": {"a": {"type": "string"}}}, '{"b": 1}', True),
    ({"properties": {"a": {"type": "string"}}}, "5", True),
    ({"properties": {"a": {}}, "additionalProperties": False}, '{"a": 1, "b": 2}', False),
    ({"properties": {"a": {}}, "additionalProperties": False}, '{"a": 1}', True),
    ({"additionalProperties": {"type": "integer"}}, '{"x": 1, "y": "s"}', False),
    ({"additionalProperties": {"type": "integer"}}, '{"x": 1, "y": 2}', True),
    ({"additionalProperties": False}, "[1]", True),
    # arrays
    ({"items": {"type": "integer"}}, "[1, 2]", True),
    ({"items": {"type": "integer"}}, '[1, "a"]', False),
    ({"items": False}, "[]", True),
    ({"items": False}, '{"a": 1}', True),
    ({"prefixItems": [{"type": "string"}, {"type": "integer"}]}, '["a", 1, null]', True),
    ({"prefixItems": [{"type": "string"}]}, "[1]", False),
    ({"prefixItems": [{"type": "string"}], "items": False}, '["a"]', True),
    ({"prefixItems": [{"type": "string"}], "items": False}, '["a", 1]', False),
    ({"prefixItems": [{}, {}]}, "[1]", True),  # fewer items than subschemas is fine
    ({"contains": {"type": "string"}}, '[1, "a"]', True),
    ({"contains": {"type": "string"}}, "[1]", False),
    ({"contains": {"type": "string"}}, "[]", False),  # an empty array contains nothing
    ({"contains": True}, "[]", False),
    ({"contains": False}, '"x"', True),
    # combinators
    ({"allOf": [{"type": "integer"}, {"minimum": 3}]}, "5", True),
    ({"allOf": [{"type": "integer"}, {"minimum": 3}]}, "2", False),
    ({"anyOf": [{"type": "string"}, {"minimum": 3}]}, "5", True),
    ({"anyOf": [{"type": "string"}, {"minimum": 3}]}, "2", False),
    ({"oneOf": [{"type": "integer"}, {"minimum": 3}]}, "5", False),  # both match
    ({"oneOf": [{"type": "integer"}, {"minimum": 3}]}, "2", True),
    ({"oneOf": [{"type": "string"}, {"type": "integer"}]}, "[]", False),  # none match
    ({"oneOf": [{"type": "string"}, {"minimum": 3}]}, '"s"', False),  # `minimum` ignores strings
    ({"oneOf": [True, True, False]}, "1", False),
    ({"not": {"type": "string"}}, "1", True),
    ({"not": {"type": "string"}}, '"s"', False),
    ({"not": True}, "1", False),
    ({"if": {"type": "string"}, "then": {"minLength": 2}}, '"a"', False),
    ({"if": {"type": "string"}, "then": {"minLength": 2}}, '"ab"', True),
    ({"if": {"type": "string"}, "then": {"minLength": 2}}, "1", True),
    ({"if": {"type": "string"}, "else": {"type": "integer"}}, "true", False),
    ({"if": {"type": "string"}, "else": {"type": "integer"}}, "3", True),
    ({"if": {"type": "string"}, "else": {"type": "integer"}}, '"s"', True),
    ({"if": False, "then": False}, "1", True),
    ({"if": True}, "1", True),
    ({"then": False}, "1", True),  # `then` and `else` alone do nothing
    ({"else": False}, "1", True),
    # numeric bounds are exact
    ({"minimum": 1}, "1", True),
    ({"minimum": 1}, "0.9999999999999999", False),
    ({"maximum": 0.3}, "0.30", True),
    ({"maximum": 0.3}, "0.30000000000000004", False),  # 0.1 + 0.2 in binary
    ({"maximum": 10**30}, "1e30", True),
    ({"exclusiveMinimum": 1}, "1.0", False),
    ({"exclusiveMinimum": 1}, "1.0000001", True),
    ({"exclusiveMaximum": 1}, "1", False),
    ({"exclusiveMaximum": 1}, "0.9", True),
    ({"exclusiveMaximum": 0.1}, "0.1", False),
    ({"minimum": -0.5, "maximum": 0.5}, "-0.0", True),
    ({"minimum": 1}, '"a"', True),  # numbers only
    ({"minimum": 1}, "true", True),
    ({"maximum": 0}, "false", True),
    # multipleOf is exact for integers and decimals
    ({"multipleOf": 3}, "9", True),
    ({"multipleOf": 3}, "10", False),
    ({"multipleOf": 0.1}, "0.3", True),  # binary floating point would say no
    ({"multipleOf": 0.1}, "0.35", False),
    ({"multipleOf": 0.01}, "19.99", True),
    ({"multipleOf": 0.01}, "19.999", False),
    ({"multipleOf": 2}, "4.0", True),
    ({"multipleOf": 2}, "5.0", False),
    ({"multipleOf": 0.5}, "1e300", True),
    ({"multipleOf": 7}, "1e-300", False),
    ({"multipleOf": 1e-300}, "3", True),
    ({"multipleOf": 3}, str(3 * 10**4000), True),
    ({"multipleOf": 3}, str(3 * 10**4000 + 1), False),
    ({"multipleOf": 3}, '"x"', True),
    ({"multipleOf": 3}, "true", True),
    # lengths count code points
    ({"minLength": 2}, '"\\ud83d\\ude00"', False),  # one emoji is one character
    ({"maxLength": 1}, '"\\ud83d\\ude00"', True),
    ({"minLength": 2, "maxLength": 3}, '"abc"', True),
    ({"maxLength": 2}, '"abc"', False),
    ({"minLength": 1}, '""', False),
    ({"minLength": 5}, "[1]", True),
    # sizes
    ({"minItems": 2}, "[1]", False),
    ({"maxItems": 1}, "[1]", True),
    ({"maxItems": 0}, "[1]", False),
    ({"minProperties": 1}, "{}", False),
    ({"maxProperties": 1}, '{"a": 1, "b": 2}', False),
    ({"maxProperties": 2}, '{"a": 1, "b": 2}', True),
    ({"minItems": 1}, "{}", True),
    ({"minProperties": 1}, "[]", True),
    # annotations are ignored
    ({"title": "t", "description": "d", "default": 1, "examples": [2], "$comment": "c"}, "5", True),
    ({"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "string"}, "5", False),
]


@pytest.mark.parametrize(("schema", "text", "expected"), CASES)
def test_keyword_semantics(schema, text, expected):
    assert ok(schema, text) is expected


def test_a_failure_names_the_keyword_and_a_path_built_from_the_schema():
    schema = {
        "type": "object",
        "properties": {"list": {"items": {"properties": {"n": {"type": "integer"}}}}},
        "additionalProperties": {"type": "string"},
    }
    result = evaluate(
        schema, json.loads('{"list": [{"n": 1}, {"n": "x"}], "SECRET-KEY": 5}'), budget=BIG
    )
    assert not result.valid
    assert set(result.failures) == {
        Failure("type", ("list", 1, "n")),
        Failure("type", ("*",)),  # an additional property's name is never used
    }


def test_combinators_report_themselves_and_conditionals_report_the_branch():
    result = evaluate({"anyOf": [{"type": "string"}, {"type": "null"}]}, 1, budget=BIG)
    assert result.failures == (Failure("anyOf", ()),)
    result = evaluate({"if": True, "then": {"properties": {"a": False}}}, {"a": 1}, budget=BIG)
    assert result.failures == (Failure("false", ("a",)),)
    result = evaluate({"required": ["a"], "contains": True}, {}, budget=BIG)
    assert result.failures == (Failure("required", ()),)


def test_failures_are_limited_and_evaluation_stops_there():
    result = evaluate({"items": {"type": "string"}}, list(range(10_000)), budget=BIG)
    assert len(result.failures) == MAX_FAILURES
    # the finiteness check reads every value (one step per 16); the keywords stopped early
    assert result.steps_used < 10_000 // 16 + 100
    result = evaluate({"items": {"type": "string"}}, [1, 2], budget=BIG, max_failures=1)
    assert len(result.failures) == 1


# ---- the budget


def test_the_budget_stops_the_evaluation_with_a_budget_failure():
    schema = {"items": {"anyOf": [*[{"type": "string"}] * 100, {"type": "integer"}]}}
    result = evaluate(schema, list(range(1000)), budget=5_000)
    assert not result.valid
    assert result.failures == (Failure(BUDGET_EXCEEDED, ()),)
    assert 5_000 < result.steps_used < 5_050


def test_the_budget_wins_over_recorded_failures():
    schema = {"items": {"anyOf": [{"type": "string"}] * 100}}
    result = evaluate(schema, [1, *range(1000)], budget=150, max_failures=5)
    assert result.failures == (Failure(BUDGET_EXCEEDED, ()),)


def test_a_valid_value_within_the_budget_is_valid():
    schema = {"items": {"anyOf": [*[{"type": "string"}] * 100, {"type": "integer"}]}}
    needed = evaluate(schema, list(range(10)), budget=BIG).steps_used
    assert evaluate(schema, list(range(10)), budget=needed).valid
    assert not evaluate(schema, list(range(10)), budget=needed - 1).valid


def test_steps_are_counted_for_what_is_actually_done():
    schema = {"items": {"type": "integer"}}
    small = evaluate(schema, list(range(10)), budget=BIG).steps_used
    large = evaluate(schema, list(range(1000)), budget=BIG).steps_used
    assert large > small * 50


def test_comparing_long_strings_is_charged_by_length():
    cheap = evaluate({"const": "x" * 1000}, "y" * 1000, budget=BIG).steps_used
    short = evaluate({"const": "x"}, "y", budget=BIG).steps_used
    assert cheap >= short + 1000 // 64


def test_arithmetic_on_large_integers_is_charged_by_size():
    small = evaluate({"multipleOf": 3}, 9, budget=BIG).steps_used
    large = evaluate({"multipleOf": 3}, 3 * 10**4000, budget=BIG).steps_used
    assert large >= small + 13_000 // 512  # 10**4000 has over 13,000 bits


def test_exact_comparison_beyond_what_a_float_holds_is_charged_by_size():
    native = evaluate({"minimum": 0.5}, 2**53, budget=BIG).steps_used
    exact = evaluate({"minimum": 0.5}, 2**53 + 1, budget=BIG).steps_used
    huge = evaluate({"minimum": 0.5}, 3 * 10**4000, budget=BIG).steps_used
    assert native < exact - 10 < huge - 30
    tiny = evaluate({"multipleOf": 1e-300}, 3, budget=BIG).steps_used
    plain = evaluate({"multipleOf": 0.5}, 3, budget=BIG).steps_used
    assert tiny >= plain + 2 * (300 // 4)


def test_a_large_number_of_required_names_is_charged():
    names = [f"r{i}" for i in range(200)]
    few = evaluate({"required": names[:1]}, {}, budget=BIG).steps_used
    many = evaluate({"required": names}, {n: 1 for n in names}, budget=BIG).steps_used
    assert many >= few + 200 // 4 - 1


# ---- depth


def deep_schema_and_value():
    from tars.gateway.schema_check import MAX_OUTPUT_DEPTH, MAX_SCHEMA_DEPTH

    schema: dict | bool = True
    for _ in range(MAX_SCHEMA_DEPTH - 1):
        schema = {"items": schema, "anyOf": [True], "not": False}
    deep: list = []
    for _ in range(MAX_OUTPUT_DEPTH - 1):
        deep = [deep]
    return schema, deep


def test_a_schema_and_an_output_at_their_depth_caps_evaluate_without_recursion_errors():
    schema, deep = deep_schema_and_value()
    assert evaluate(schema, deep, budget=BIG).valid
    assert evaluate({"const": deep}, deep, budget=BIG).valid  # equality uses its own stack


def test_the_depth_caps_also_hold_in_a_worker_thread():
    """The gateway evaluates in a worker thread, whose stack can be smaller."""
    schema, deep = deep_schema_and_value()
    outcome = []
    thread = threading.Thread(
        target=lambda: outcome.append(
            (evaluate(schema, deep, budget=BIG).valid, evaluate({"const": deep}, deep, budget=BIG))
        )
    )
    thread.start()
    thread.join()
    assert outcome and outcome[0][0] and outcome[0][1].valid


# ---- shapes


@pytest.mark.parametrize(
    "node",
    [
        {"type": "nope"},
        {"type": []},
        {"type": ["string", "string"]},
        {"type": 5},
        {"required": "a"},
        {"required": ["a", "a"]},
        {"required": [1]},
        {"enum": "a"},
        {"examples": 1},
        {"title": 5},
        {"description": None},
        {"$schema": 1},
        {"minimum": "1"},
        {"minimum": True},
        {"maximum": float("nan")},
        {"exclusiveMaximum": float("inf")},
        {"multipleOf": 0},
        {"multipleOf": -1},
        {"multipleOf": False},
        {"minLength": -1},
        {"minLength": 1.5},
        {"maxItems": True},
        {"maxProperties": None},
    ],
)
def test_keywords_with_values_of_the_wrong_kind_are_refused(node):
    with pytest.raises(SchemaShapeError):
        check_keyword_shapes(node)


def test_well_formed_keywords_pass():
    check_keyword_shapes(
        {"type": ["string", "null"], "required": ["a"], "enum": [], "minimum": 0.5, "multipleOf": 2}
    )


def test_neither_a_marker_in_the_output_nor_one_in_the_schema_reaches_a_failure():
    marker = "SECRET-MARKER-123"
    schema = {
        "description": marker,
        "title": marker,
        "$comment": marker,
        "properties": {"a": {"description": marker, "type": "integer", "enum": [marker]}},
        "additionalProperties": {"type": "integer", "const": marker},
    }
    result = evaluate(schema, json.loads(json.dumps({"a": marker, marker: marker})), budget=BIG)
    assert not result.valid and marker not in repr(result)


# ---- numbers that are not JSON

NON_FINITE = [float("nan"), float("inf"), float("-inf")]
NUMBER_SCHEMAS = [
    {},
    True,
    {"type": "number"},
    {"minimum": 0},
    {"maximum": 0},
    {"exclusiveMinimum": 0, "exclusiveMaximum": 1},
    {"multipleOf": 1},
    {"multipleOf": 0.5},
    {"enum": [1, 2.5]},
    {"const": 1},
    {"not": {"type": "string"}},
]


@pytest.mark.parametrize("schema", NUMBER_SCHEMAS)
@pytest.mark.parametrize("number", NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("where", ["alone", "in-array", "in-object", "deep"])
def test_a_number_that_is_not_finite_is_never_valid_and_never_raises(schema, number, where):
    """Such a value cannot come from parsing JSON (parsing refuses it), but the evaluator does
    not rely on that: the value is invalid wherever it is, with a fixed failure."""
    instance = {
        "alone": number,
        "in-array": [1, number],
        "in-object": {"a": number},
        "deep": {"a": [{"b": [number]}]},
    }[where]
    nested = schema if where == "alone" else {"items": schema, "additionalProperties": schema}
    result = evaluate(nested, instance, budget=BIG)
    assert not result.valid
    assert result.failures == (Failure(NOT_JSON, ()),)
    assert "nan" not in repr(result).lower() and "inf" not in repr(result).lower()
