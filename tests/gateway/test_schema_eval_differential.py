"""Cross-check the metered evaluator against a reference validator.

`jsonschema` is a development dependency only: the gateway never imports it. Random schemas
built from the allowed keywords and random instances must get the same verdict from both. The
run is derandomised, so it checks the same examples on every machine.

Where the two are allowed to differ, the generator stays away on purpose, and
`test_schema_eval.py` pins this evaluator's behaviour instead:

- `multipleOf` with a divisor that binary floating point cannot hold exactly (0.1, 0.01): the
  reference divides floats and says 0.3 is not a multiple of 0.1; this evaluator divides exact
  decimals, as the specification asks. Divisors here are integers and halves and quarters,
  which floats hold exactly.
- `multipleOf` with any non-integer divisor when the quotient is too large for a float to
  hold its fraction: the reference's float division can round to a whole number, so it says
  9007199254740991 (2**53 - 1) is a multiple of 1.5; exactly it is not. Even a divisor floats
  hold exactly (1.5) shows this near 2**53, so instances here stay small.
- numbers beyond 2**53: the reference compares a float by its binary value, this evaluator by
  the decimal its text spells (`1e30` equals 10**30 here, not there; `2.0**71` is below
  `maximum: 2361183241434822600000` here). Numbers here stay small.

`test_the_known_differences_are_where_the_reference_uses_binary_floats` pins one example of
each class, with both verdicts.
"""

import json

import jsonschema
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tars.gateway.schema_eval import EVALUATED_KEYWORDS, check_keyword_shapes, evaluate

EXAMPLES = 5_000

NAMES = st.sampled_from(["a", "b", "c"])
KEYS = st.sampled_from(["a", "b", "c", "d"])
NUMBERS = st.one_of(
    st.integers(-6, 6),
    st.sampled_from([0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1.5, 2.5, 100.0, 1e-5, 3.0, 0.25, 0.75]),
    st.floats(-6, 6, allow_nan=False, allow_infinity=False),
)
SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    NUMBERS,
    st.text(alphabet="abé\U0001f600", max_size=4),
)
VALUES = st.recursive(
    SCALARS,
    lambda inner: st.one_of(st.lists(inner, max_size=4), st.dictionaries(KEYS, inner, max_size=4)),
    max_leaves=10,
)
BOUND = st.one_of(st.integers(-5, 5), st.sampled_from([0.5, 1.5, -0.5, 2.5, 0.0, 1.0]))
DIVISOR = st.sampled_from([1, 2, 3, 4, 0.5, 0.25, 1.5, 2.0])
SIZE = st.integers(0, 4)
TYPES = st.one_of(
    st.sampled_from(["null", "boolean", "object", "array", "string", "number", "integer"]),
    st.lists(
        st.sampled_from(["null", "boolean", "object", "array", "string", "number", "integer"]),
        min_size=1,
        max_size=3,
        unique=True,
    ),
)

LEAVES = st.one_of(
    st.just(True),
    st.just(False),
    st.just({}),
    st.builds(lambda t: {"type": t}, TYPES),
    st.builds(lambda v: {"enum": v}, st.lists(VALUES, max_size=3)),
    st.builds(lambda v: {"const": v}, VALUES),
    st.builds(lambda n: {"minimum": n}, BOUND),
    st.builds(lambda n: {"maximum": n}, BOUND),
    st.builds(lambda n: {"exclusiveMinimum": n}, BOUND),
    st.builds(lambda n: {"exclusiveMaximum": n}, BOUND),
    st.builds(lambda n: {"multipleOf": n}, DIVISOR),
    st.builds(lambda n: {"minLength": n}, SIZE),
    st.builds(lambda n: {"maxLength": n}, SIZE),
    st.builds(lambda n: {"minItems": n}, SIZE),
    st.builds(lambda n: {"maxItems": n}, SIZE),
    st.builds(lambda n: {"minProperties": n}, SIZE),
    st.builds(lambda n: {"maxProperties": n}, SIZE),
    st.builds(lambda r: {"required": r}, st.lists(NAMES, max_size=3, unique=True)),
    st.just({"title": "t", "description": "d", "default": 1, "examples": [], "$comment": "c"}),
    # equality between values that Python equates and JSON does not
    st.sampled_from(
        [{"const": 0}, {"const": 1}, {"enum": [True, 1.0]}, {"const": [1]}, {"const": {"a": 0}}]
    ),
)


def merge(*parts):
    """Several schema objects as one (later keys win); a boolean schema stays as it is."""
    if not all(isinstance(p, dict) for p in parts):
        return parts[0]
    out: dict = {}
    for p in parts:
        out.update(p)
    return out


def extend(children):
    lists = st.lists(children, min_size=1, max_size=3)
    return st.one_of(
        st.builds(lambda c: {"items": c}, children),
        st.builds(lambda c: {"contains": c}, children),
        st.builds(lambda c: {"not": c}, children),
        st.builds(lambda c: {"additionalProperties": c}, children),
        st.builds(lambda c: {"prefixItems": c}, lists),
        st.builds(lambda p, i: {"prefixItems": p, "items": i}, lists, children),
        st.builds(lambda c: {"allOf": c}, lists),
        st.builds(lambda c: {"anyOf": c}, lists),
        st.builds(lambda c: {"oneOf": c}, lists),
        st.builds(lambda c: {"properties": c}, st.dictionaries(NAMES, children, max_size=3)),
        st.builds(
            lambda p, a: {"properties": p, "additionalProperties": a},
            st.dictionaries(NAMES, children, max_size=3),
            children,
        ),
        st.builds(
            lambda i, t, e: {
                k: v for k, v in (("if", i), ("then", t), ("else", e)) if v is not None
            },
            children,
            st.one_of(st.none(), children),
            st.one_of(st.none(), children),
        ),
        st.builds(lambda t, e: {"then": t, "else": e}, children, children),
        st.builds(merge, children, children),
        st.builds(merge, children, LEAVES, LEAVES),
    )


SCHEMAS = st.recursive(LEAVES, extend, max_leaves=8)


def check_shapes_and_collect(schema) -> list:
    """Check that every generated schema is one the gateway would accept, and collect the
    values it names (`enum`, `const`, bounds), so instances can hit them exactly."""
    named: list = []
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            check_keyword_shapes(node)
            for key, value in node.items():
                if key in (
                    "items",
                    "contains",
                    "not",
                    "additionalProperties",
                    "if",
                    "then",
                    "else",
                ):
                    stack.append(value)
                elif key in ("prefixItems", "allOf", "anyOf", "oneOf"):
                    stack.extend(value)
                elif key == "properties":
                    stack.extend(value.values())
                elif key == "enum":
                    named.extend(value)
                elif key in ("const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
                    named.append(value)
    return named


# twins: values that are equal in Python but not in JSON, or the other way round
TWINS = [True, False, 0, 1, 1.0, 0.0, -0.0, None, "", "ab", "\u00e9\u00e9", "\U0001f600", [], {}]


@settings(
    derandomize=True,
    max_examples=EXAMPLES,
    deadline=None,
    database=None,
    suppress_health_check=list(HealthCheck),
)
@given(schema=SCHEMAS, data=st.data())
def test_the_evaluator_agrees_with_the_reference_validator(schema, data):
    named = check_shapes_and_collect(schema)
    # most instances are built from what the schema names, so bounds and equality are hit
    # exactly, not only by chance
    near = st.sampled_from(named + TWINS)
    instance = data.draw(
        st.one_of(
            VALUES,
            near,
            st.lists(near, max_size=3),
            st.dictionaries(KEYS, near, max_size=3),
        )
    )
    value = json.loads(json.dumps(instance))  # exactly what a model's output would parse to
    reference = jsonschema.Draft202012Validator(schema).is_valid(value)
    ours = evaluate(schema, value, budget=10**9).valid
    assert ours == reference, (schema, value)


def test_the_generator_reaches_every_evaluated_keyword():
    """A keyword the generator never produces would never be cross-checked."""
    seen: set[str] = set()

    @settings(derandomize=True, max_examples=500, database=None, deadline=None)
    @given(schema=SCHEMAS)
    def collect(schema):
        stack = [schema]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                seen.update(node)
                for value in node.values():
                    if isinstance(value, dict | bool):
                        stack.append(value)
                    elif isinstance(value, list):
                        stack.extend(v for v in value if isinstance(v, dict | bool))
                if "properties" in node:
                    stack.extend(node["properties"].values())

    collect()
    assert seen >= EVALUATED_KEYWORDS, sorted(EVALUATED_KEYWORDS - seen)


@pytest.mark.parametrize(
    ("schema", "text", "ours"),
    [
        ({"multipleOf": 0.1}, "0.3", True),
        ({"multipleOf": 1.5}, "9007199254740991", False),
        ({"multipleOf": 1.5}, "9007199254740992.0", False),
        ({"const": 10**30}, "1e30", True),
        ({"maximum": 2361183241434822600000}, "2361183241434822606848.0", True),
    ],
    ids=["non-binary-divisor", "quotient-near-2**53", "float-near-2**53", "equality", "bound"],
)
def test_the_known_differences_are_where_the_reference_uses_binary_floats(schema, text, ours):
    value = json.loads(text)
    assert evaluate(schema, value, budget=10**9).valid is ours
    assert jsonschema.Draft202012Validator(schema).is_valid(value) is not ours
