"""The metered evaluator: what each allowed keyword means, how its work is counted, and that
nothing from the instance or the schema text reaches a failure."""

import json
import threading
import time

import pytest

from tars.gateway.schema_eval import (
    _FRACTION_COMPARE_STEPS,
    _FRACTION_MULTIPLE_STEPS,
    BUDGET_EXCEEDED,
    MAX_FAILURES,
    MAX_NUMBER_CHARS,
    NOT_JSON,
    TOO_DEEP,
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
    ({"multipleOf": 3}, str(3 * 10**38), True),
    ({"multipleOf": 3}, str(3 * 10**38 + 1), False),
    ({"multipleOf": 10**39 + 7}, str((10**39 + 7) * 9), True),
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
    # the finiteness check reads every value (one step per four); the keywords stopped early
    assert result.steps_used < 10_000 // 4 + 100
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


def test_exact_comparison_through_fractions_costs_its_fixed_charge():
    """With numbers bounded in length, every numeric operation takes bounded time; the ones
    that need fractions are charged their measured share."""
    native = evaluate({"minimum": 0.5}, 2**53, budget=BIG).steps_used
    exact = evaluate({"minimum": 0.5}, 2**53 + 1, budget=BIG).steps_used
    assert exact - native == _FRACTION_COMPARE_STEPS - 1
    integers = evaluate({"multipleOf": 3}, 10**39, budget=BIG).steps_used
    fractions = evaluate({"multipleOf": 1e-300}, 3, budget=BIG).steps_used
    assert fractions - integers == _FRACTION_MULTIPLE_STEPS - 1


def test_a_large_number_of_required_names_is_charged():
    names = [f"r{i}" for i in range(200)]
    few = evaluate({"required": names[:1]}, {}, budget=BIG).steps_used
    many = evaluate({"required": names}, {n: 1 for n in names}, budget=BIG).steps_used
    assert many >= few + 199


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


# ---- numbers beyond the literal limit, and other values that are not returnable JSON

LONG_DIVISOR = int("3" + "1" * 2149)
LONG_DIVISOR_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {"items": {"not": {"anyOf": [{"multipleOf": LONG_DIVISOR + i} for i in range(27)]}}}
    },
}


def test_integers_beyond_the_literal_limit_are_not_evaluated():
    """Long integers would make arithmetic cost grow with the square of their size; a value
    holding one is refused by the scan before any keyword runs."""
    instance = {"a": [int("7" * 4300)] * 477}
    result = evaluate(LONG_DIVISOR_SCHEMA, instance, budget=300_000)
    assert result.failures == (Failure(NOT_JSON, ()),)
    assert result.steps_used < 200


@pytest.mark.parametrize(
    "number",
    [10**MAX_NUMBER_CHARS, -(10**MAX_NUMBER_CHARS)],
    ids=["positive", "negative"],
)
def test_the_integer_limit_is_the_literal_limit(number):
    assert evaluate({}, {"n": number - (1 if number > 0 else -1)}, budget=BIG).valid
    assert evaluate({}, {"n": number}, budget=BIG).failures == (Failure(NOT_JSON, ()),)


@pytest.mark.parametrize(
    "value",
    ["\ud800", "x\udfffy", {"\ud800": 1}, ["ok", "\udc00"]],
    ids=["high", "low", "key", "nested"],
)
def test_a_lone_surrogate_anywhere_is_not_returnable_json(value):
    result = evaluate({}, {"a": value}, budget=BIG)
    assert result.failures == (Failure(NOT_JSON, ()),)


def test_paired_surrogates_and_other_text_are_fine():
    assert evaluate({}, {"a": "café \U0001f600", "é": 1}, budget=BIG).valid


def test_nesting_beyond_the_given_depth_is_its_own_failure():
    deep: list = []
    for _ in range(9):
        deep = [deep]
    assert evaluate({}, deep, budget=BIG, max_depth=10).valid
    assert evaluate({}, [deep], budget=BIG, max_depth=10).failures == (Failure(TOO_DEEP, ()),)


# ---- equality pays for what it queues


def test_array_equality_is_charged_for_every_pair_it_queues():
    """A difference in the last element ends the comparison after one pair; the queued pairs
    must already be paid for."""
    entries = [[*range(199), 10**6 + i] for i in range(50)]
    one = evaluate({"enum": entries}, list(range(200)), budget=BIG).steps_used
    assert one >= 50 * 200


def test_the_long_array_equality_shape_stops_at_the_budget_in_steps():
    entries = [[*range(199), 10**6 + i] for i in range(50)]
    schema = {"items": {"not": {"enum": entries}}}
    result = evaluate(schema, [list(range(200))] * 2_000, budget=300_000)
    assert result.failures == (Failure(BUDGET_EXCEEDED, ()),)
    assert 300_000 < result.steps_used < 300_000 + 300


# ---- schema values that are not JSON, when evaluate is called directly


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"]
)
@pytest.mark.parametrize(
    "make",
    [
        lambda b: {"const": b},
        lambda b: {"enum": [1, b]},
        lambda b: {"const": [b]},
        lambda b: {"minimum": b},
        lambda b: {"maximum": b},
        lambda b: {"exclusiveMinimum": b},
        lambda b: {"exclusiveMaximum": b},
        lambda b: {"multipleOf": b},
    ],
    ids=["const", "enum", "const-nested", "min", "max", "xmin", "xmax", "multipleOf"],
)
@pytest.mark.parametrize("instance", [5, 123.5, 99999999999999999999, [5]], ids=str)
def test_a_schema_number_that_is_not_finite_never_validates_and_never_raises(bad, make, instance):
    schema = make(bad)
    if isinstance(instance, list):
        schema = {"items": schema}
    result = evaluate(schema, instance, budget=BIG)
    assert not result.valid


HUGE = 10**20_000 + 1  # far beyond the literal limit; only an in-process caller can build it


@pytest.mark.parametrize(
    "schema",
    [
        {"minimum": HUGE},
        {"maximum": -HUGE},
        {"exclusiveMinimum": HUGE},
        {"exclusiveMaximum": HUGE},
        {"multipleOf": HUGE},
        {"enum": [HUGE, [HUGE], {"a": HUGE}]},
        {"const": {"a": [HUGE]}},
    ],
    ids=["minimum", "maximum", "xmin", "xmax", "multipleOf", "enum", "const"],
)
@pytest.mark.parametrize("instance", [1.5e300, 3, 2**60 + 1, [1.5e-300]], ids=str)
def test_a_schema_integer_beyond_the_limit_passed_directly_does_bounded_work(schema, instance):
    """Such a number equals nothing and satisfies no bound or `multipleOf`, at a fixed charge,
    so no arithmetic ever runs on it."""
    wrapped = {"items": schema} if isinstance(instance, list) else schema
    started = time.perf_counter()
    result = evaluate(wrapped, instance, budget=BIG)
    assert time.perf_counter() - started < 0.05
    assert not result.valid and result.steps_used < 200


def test_the_long_integer_schema_passed_directly_ends_in_few_steps():
    instance = {"a": [int("7" * 39)] * 477}
    result = evaluate(LONG_DIVISOR_SCHEMA, instance, budget=300_000)
    # every divisor is beyond the limit, so `multipleOf` fails each, `anyOf` fails, `not` holds
    assert result.valid and result.steps_used < 477 * 27 * 8


def test_a_list_of_type_names_is_charged_per_name():
    names = ["null", "boolean", "object", "array", "string", "integer", "number"]
    one = evaluate({"type": "number"}, 1.5, budget=BIG).steps_used
    seven = evaluate({"type": names}, 1.5, budget=BIG).steps_used
    assert seven - one >= len(names) - 1
