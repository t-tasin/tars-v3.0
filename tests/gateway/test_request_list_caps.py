"""Long lists and many fields in a request body are refused with one error.

A body may be up to 8 MiB. Left to the model's item checks, 8 MiB of invalid items in a list
field builds one validation error per item: about four million errors, over a gigabyte of
memory and most of a second of work for one request. Each list field of a request is
compared with its cap before any item is checked, and a body with more fields than the model
has is refused before any field is checked, so such a body costs only its parsing. The memory
a check takes is measured in a separate process, as the growth of its peak resident size,
because the validation errors are made outside Python's own allocator.
"""

import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from tars.gateway.app import MAX_BODY_BYTES
from tars.gateway.errors import InvalidRequest
from tars.gateway.schemas import (
    MAX_MESSAGES,
    MAX_TOOLS,
    EmbedRequest,
    GatewayRequest,
    PromptRequest,
)

HEAD = '{"purpose":"core.smoke","alias":"fix-cheap","max_cost_usd":"1","max_tokens":100,'
USER = '{"role":"user","content":"x"}'

# Measured on an 8 MiB body of the integer 1 repeated in `messages` (Apple M1 Pro, Python
# 3.12, best of three): one error per item took 1.7 GB more than the peak before it; refused
# before the items are checked, 0.14 GB. Eight MiB of `{}` items, which pass the item check,
# take 0.27 GB just to be parsed. The ceiling sits above parsing and far below the per-item
# errors.
PEAK_GROWTH_CEILING = 400 * 1024 * 1024


def list_body(field: str, item: str, count: int | None = None) -> bytes:
    """A request whose `field` is a list of `item`, as many as fit in the body cap when no
    count is given."""
    rest = "" if field == "messages" else f'"messages":[{USER}],'
    start = HEAD + rest + f'"{field}":['
    if count is None:
        count = (MAX_BODY_BYTES - len(start) - 2) // (len(item) + 1)
    body = (start + ",".join([item] * count) + "]}").encode()
    assert len(body) <= MAX_BODY_BYTES
    return body


def many_fields_body(head: str) -> bytes:
    """`head` followed by as many unknown fields as fit in the body cap."""
    count = (MAX_BODY_BYTES - len(head) - 2) // 14
    body = (head + ",".join(f'"x{i:08d}":1' for i in range(count)) + "}").encode()
    assert len(body) <= MAX_BODY_BYTES
    return body


CHILD = """
import resource, sys
from pydantic import ValidationError
from tars.gateway.errors import InvalidRequest
from tars.gateway import schemas
body = sys.stdin.buffer.read()
model = getattr(schemas, sys.argv[1])
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
try:
    model.model_validate_json(body)
    outcome = "accepted"
except ValidationError as exc:
    outcome = f"{exc.error_count()} validation errors"
except InvalidRequest as exc:
    outcome = exc.reason
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
scale = 1 if sys.platform == "darwin" else 1024
print((after - before) * scale, outcome)
"""


def peak_growth(model: str, body: bytes) -> tuple[int, str]:
    """Validate `body` with the named model in a fresh process; return how much its peak
    resident size grew, in bytes, and how the body was refused."""
    done = subprocess.run(
        [sys.executable, "-c", CHILD, model], input=body, capture_output=True, check=True
    )
    growth, outcome = done.stdout.decode().split(" ", 1)
    return int(growth), outcome.strip()


@pytest.mark.parametrize(
    ("field", "reason"), [("messages", "too_many_messages"), ("tools", "too_many_tools")]
)
@pytest.mark.parametrize("item", ["1", "{}", USER], ids=["invalid", "empty", "valid-shape"])
def test_eight_mib_of_list_items_is_one_refusal_within_the_memory_ceiling(field, reason, item):
    growth, outcome = peak_growth("GatewayRequest", list_body(field, item))
    assert outcome == reason
    assert growth < PEAK_GROWTH_CEILING, growth


@pytest.mark.parametrize(
    ("field", "cap", "reason"),
    [("messages", MAX_MESSAGES, "too_many_messages"), ("tools", MAX_TOOLS, "too_many_tools")],
)
def test_a_list_one_over_its_cap_is_refused_and_one_at_it_is_read(field, cap, reason):
    item = USER if field == "messages" else '{"name":"t"}'
    request = GatewayRequest.model_validate_json(list_body(field, item, cap))
    assert len(getattr(request, field)) == cap
    with pytest.raises(InvalidRequest) as e:
        GatewayRequest.model_validate_json(list_body(field, item, cap + 1))
    assert e.value.reason == reason


@pytest.mark.parametrize(
    ("field", "cap", "reason"),
    [("messages", MAX_MESSAGES, "too_many_messages"), ("tools", MAX_TOOLS, "too_many_tools")],
)
def test_the_cap_comes_before_any_item_is_checked(field, cap, reason):
    """Items that are not even objects: the length alone decides."""
    with pytest.raises(InvalidRequest) as e:
        GatewayRequest.model_validate_json(list_body(field, "1", cap + 1))
    assert e.value.reason == reason


def test_the_caps_hold_for_a_request_made_in_process():
    with pytest.raises(InvalidRequest) as e:
        GatewayRequest(
            purpose="core.smoke",
            alias="fix-cheap",
            messages=[{"role": "user", "content": "x"}] * (MAX_MESSAGES + 1),
            max_cost_usd="1",
            max_tokens=1,
        )
    assert e.value.reason == "too_many_messages"


@pytest.mark.parametrize(
    ("model", "head"),
    [
        ("GatewayRequest", HEAD + f'"messages":[{USER}],'),
        ("EmbedRequest", '{"purpose":"core.smoke","alias":"embed","texts":["x"],'),
        ("PromptRequest", '{"purpose":"core.smoke","text":"x",'),
    ],
)
def test_eight_mib_of_unknown_fields_is_one_error_within_the_memory_ceiling(model, head):
    growth, outcome = peak_growth(model, many_fields_body(head))
    assert outcome == "1 validation errors"
    assert growth < PEAK_GROWTH_CEILING, growth


@pytest.mark.parametrize("model", [GatewayRequest, EmbedRequest, PromptRequest])
def test_a_few_unknown_fields_are_each_named(model):
    """Within the number of fields the model has, unknown fields are reported as before."""
    body = {"purpose": "core.smoke", "zzz_one": 1}
    with pytest.raises(ValidationError) as e:
        model.model_validate_json(json.dumps(body))
    assert "zzz_one" in {err["loc"][0] for err in e.value.errors() if err["loc"]}


def test_eight_mib_of_invalid_texts_is_one_error_within_the_memory_ceiling():
    head = '{"purpose":"core.smoke","alias":"embed","texts":['
    count = (MAX_BODY_BYTES - len(head) - 2) // 2
    growth, outcome = peak_growth("EmbedRequest", (head + ",".join(["1"] * count) + "]}").encode())
    assert outcome == "1 validation errors"
    assert growth < PEAK_GROWTH_CEILING, growth
