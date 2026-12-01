import json
import random
import time
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha1, sha256
from uuid import UUID

import pytest
from pydantic import BaseModel

from tars.core.redaction import redact_json_text, redact_obj, redact_text

# Samples are assembled at runtime so that no source line looks like a real credential.
ANTHROPIC = "sk" + "-ant-" + "api03-" + "FAKE" * 3
GITHUB = "gh" + "p_" + "a1B2" * 6
GITHUB_PAT = "github" + "_pat_" + "Zz9" * 10
JWT = ".".join(["eyJ" + "a" * 12, "eyJ" + "b" * 12, "c" * 16])
AWS = "AK" + "IA" + "ABCDEFGH" * 2
GENERIC_SK = "sk" + "-" + "Qw3rTy" * 5
EMAIL = "jane.doe@example.com"
PHONE = "+1 415 555 0100"


def _luhn_complete(body: str) -> str:
    """The digits with a check digit appended, so the result passes the Luhn check."""
    total = 0
    for index, char in enumerate(reversed(body)):
        value = int(char) * (2 if index % 2 == 0 else 1)
        total += value - 9 if value > 9 else value
    return body + str((10 - total % 10) % 10)


CARD_DIGITS = _luhn_complete("5" + "2468" * 3 + "13")  # 16 digits
CARD = " ".join(CARD_DIGITS[i : i + 4] for i in range(0, 16, 4))
CARD_HYPHEN = CARD.replace(" ", "-")
CARD_DOT = CARD.replace(" ", ".")
CARD_BAD_LUHN = CARD_DIGITS[:-1] + str((int(CARD_DIGITS[-1]) + 1) % 10)
CARD_LEADING_ONE = _luhn_complete("1" + "2468" * 3 + "13")
EPOCH_MS = "1764590000000"

SAMPLES = [
    (f"mail {EMAIL} now", "email"),
    (f"call {PHONE}", "phone"),
    ("call (415) 555-0100", "phone"),
    ("call 415-555-0100", "phone"),
    ("call 415.555.0100", "phone"),
    ("call 415 555 0100", "phone"),
    ("call 1-415-555-0100", "phone"),
    ("call +14155550100", "phone"),
    ("call +44 20 7946 0958", "phone"),
    (f"key {ANTHROPIC}", "anthropic_key"),
    ("Authorization: Bearer abc.def.ghi" + "x" * 16, "bearer"),
    ("Bearer\n" + "t" * 20, "bearer"),
    (CARD_DIGITS, "card"),
    (CARD, "card"),
    (CARD_HYPHEN, "card"),
    (CARD_DOT, "card"),
    (f"token {GITHUB}", "github_token"),
    (f"token {GITHUB_PAT}", "github_token"),
    (f"jwt {JWT}", "jwt"),
    ("from 10.20.30.40 port 80", "ipv4"),
    (f"id {GENERIC_SK}", "secret"),
    (f"aws {AWS}", "secret"),
    ("Authorization: Basic " + "dXNlcjpwYXNz" * 2, "secret"),
    ("https://user:" + "hunter" + "2@host.example.org/p", "secret"),
    ("line\\n" + ANTHROPIC, "anthropic_key"),
    ("line\\n" + GITHUB, "github_token"),
    ("key%3D" + ANTHROPIC, "anthropic_key"),
]


@pytest.mark.parametrize("raw,kind", SAMPLES)
def test_redact_text_removes_kind(raw, kind):  # OBS-03
    assert f"[REDACTED:{kind}]" in redact_text(raw)


@pytest.mark.parametrize(
    "raw,needle",
    [
        (f"mail {EMAIL} now", EMAIL),
        (f"call {PHONE}", "415 555 0100"),
        (f"key {ANTHROPIC}", "FAKEFAKE"),
        (f"token {GITHUB}", GITHUB),
        (f"token {GITHUB_PAT}", GITHUB_PAT),
        (f"jwt {JWT}", JWT),
        (f"card {CARD}", CARD_DIGITS[-4:]),
        (f"card {CARD_DOT}", CARD_DIGITS[-4:]),
        (f"card {CARD_HYPHEN}", CARD_DIGITS[-4:]),
        ("Authorization: Bearer abc.def.ghi" + "x" * 16, "abc.def.ghi"),
        ("https://user:" + "hunter" + "2@host.example.org", "hunter2"),
        ("Authorization: Basic " + "dXNlcjpwYXNz" * 2, "dXNlcjpwYXNz"),
    ],
)
def test_redact_text_leaves_no_trace_of_the_secret(raw, needle):  # OBS-03
    assert needle not in redact_text(raw)


def test_a_url_with_a_password_keeps_its_user_and_host():
    out = redact_text("https://alice:" + "hunter" + "2@host.example.org/p")
    assert out == "https://alice:[REDACTED:secret]@host.example.org/p"


@pytest.mark.parametrize("length", [3000, 20_000])
def test_an_overlong_token_is_redacted_in_full(length):  # OBS-03
    for token in (
        "eyJ" + "a" * length + "." + "b" * length + "." + "c" * length,
        "Bearer " + "t" * length,
        "sk-ant-" + "k" * length,
        "gh" + "p_" + "G" * length,
    ):
        out = redact_text("x " + token + " y")
        assert out.startswith("x [REDACTED:") and out.endswith("] y") and len(out) < 40


PLAIN = [
    "tokens_used 12345678",
    "count 123456",
    "version 1.2.3",
    "on 2026-12-01 at 10:11:12",
    "id 123456789012",
    "nothing sensitive here",
    "tokens 1024 2048 4096",
    "total 12.345.678 EUR",
    "12 345 678",
    "100-200-300",
    "delta +1.2.3",
    "react@18.3.1",
    "build 1.2.3.4",
    "version 10.20.30.40",
    "v1.2.3.4",
    "release: 1.2.3.4",
    "at 1.2.3.4.5",
    "the bearer of this letter",
    "the bearer\nof this letter",
    "at " + EPOCH_MS,
    "ts " + CARD_LEADING_ONE,
    "id " + "9" * 19,
    CARD_BAD_LUHN,
    "999.1.1.1 is no address",
    "pi 3.141592653589793",
    "risk-management-framework-2024-final",
    "task-force-assignment-document-v2",
]


@pytest.mark.parametrize("plain", PLAIN)
def test_redact_text_leaves_ordinary_text_alone(plain):  # OBS-03
    assert redact_text(plain) == plain


def test_redact_text_keeps_the_surrounding_text():  # OBS-03
    assert redact_text(f"a {EMAIL} b") == "a [REDACTED:email] b"


def test_an_email_with_a_hex_local_part_is_still_redacted():
    local = "a1" * 16
    assert redact_text(f"{local}@example.com") == "[REDACTED:email]"


# -- identifiers survive ----------------------------------------------------------------------


def test_generated_identifiers_are_never_altered():  # OBS-03
    rng = random.Random(20260101)
    corpus = []
    for n in range(20_000):
        corpus.append(str(UUID(int=rng.getrandbits(128), version=4)))
        corpus.append(UUID(int=rng.getrandbits(128), version=4).hex)
        corpus.append(sha256(str(n).encode()).hexdigest())
        corpus.append(sha1(str(n).encode()).hexdigest())
    for sample in corpus:
        assert redact_text(sample) == sample
        assert redact_text(f"run={sample}, next") == f"run={sample}, next"


@pytest.mark.parametrize(
    "identifier",
    [
        "12345678-1234-1234-1234-123456789012",
        "12345678-5555-4444-3333-555566667777",
        "1" * 32,
        "5" * 32,
        "0" * 40,
        "4" * 64,
    ],
)
def test_all_digit_identifiers_are_not_altered(identifier):  # OBS-03
    assert redact_text(identifier) == identifier


# -- structured text ----------------------------------------------------------------------------


def test_json_text_stays_valid_json_and_loses_the_address():  # OBS-03
    text = json.dumps({"msg": "mail\n" + EMAIL, "n": 3, "k": ["a", f"{ANTHROPIC}"]})

    out = redact_json_text(text)

    parsed = json.loads(out)
    assert EMAIL not in out and ANTHROPIC not in out
    assert parsed["n"] == 3 and "[REDACTED:email]" in parsed["msg"]


def test_json_text_with_nothing_to_redact_is_returned_unchanged():
    text = '{"a":   1,  "b": [1,2]}'
    assert redact_json_text(text) == text


@pytest.mark.parametrize("text", ["plain " + EMAIL, "[not json " + EMAIL, '"' + EMAIL + '"'])
def test_redact_json_text_falls_back_to_plain_text_redaction(text):
    assert EMAIL not in redact_json_text(text)


def test_redact_obj_keeps_json_string_values_valid():
    out = redact_obj({"body": json.dumps({"m": "x\n" + EMAIL})})
    assert json.loads(out["body"]) and EMAIL not in out["body"]


# -- redact_obj -----------------------------------------------------------------------------------


@dataclass
class _Box:
    note: str
    n: int


class _Model(BaseModel):
    note: str


class _Odd:
    def __repr__(self) -> str:
        return "odd(" + ANTHROPIC + ")"


def test_redact_obj_is_recursive():  # OBS-03
    obj = {
        "to": EMAIL,
        "n": 3,
        "nested": [{"phone": PHONE}, (f"k {ANTHROPIC}", None)],
        EMAIL: "value",
    }

    out = redact_obj(obj)

    dump = json.dumps(out)
    for needle in (EMAIL, "415 555 0100", "FAKEFAKE"):
        assert needle not in dump
    assert out["n"] == 3 and out["nested"][1][1] is None
    assert isinstance(out["nested"][1], tuple)
    assert obj["to"] == EMAIL  # the input is not modified


def test_redact_obj_covers_every_container_and_leaf():  # OBS-03
    secret = f"x {ANTHROPIC}"
    out = redact_obj(
        {
            "s": {secret},
            "f": frozenset({secret}),
            "b": secret.encode(),
            "ba": bytearray(secret.encode()),
            "e": ValueError(secret),
            "d": _Box(note=secret, n=1),
            "m": _Model(note=secret),
            "o": _Odd(),
        }
    )

    assert isinstance(out["s"], set) and isinstance(out["f"], frozenset)
    assert isinstance(out["b"], str) and isinstance(out["ba"], str)
    assert "FAKEFAKE" not in repr(out)
    assert out["d"]["n"] == 1


def test_redact_obj_passes_primitives_through():
    assert redact_obj(5) == 5 and redact_obj(None) is None and redact_obj(1.5) == 1.5
    assert redact_obj(True) is True and redact_obj(Decimal("1.50")) == Decimal("1.50")
    assert isinstance(redact_obj(Decimal("1.50")), Decimal)


def test_redact_obj_survives_a_self_referencing_structure():
    loop: list = []
    loop.append(loop)
    redact_obj(loop)  # must return rather than recurse forever


def test_colliding_redacted_keys_do_not_lose_values():
    out = redact_obj({"a1@example.com": 1, "a2@example.com": 2})
    assert sorted(out.values()) == [1, 2] and len(out) == 2
    assert redact_obj({"a1@example.com": 1, "a2@example.com": 2}) == out  # deterministic


@pytest.mark.parametrize(
    "key",
    ["authorization", "Authorization", "password", "db_passwd", "client-secret", "access_token",
     "api_key", "X-Api-Key", "accessKey", "private_key", "Cookie", "set-cookie", "credentials",
     "token"],
)  # fmt: skip
@pytest.mark.parametrize("value", ["Basic abc", "hunter2", 12345, True, ["a"], {"a": "b"}])
def test_values_under_secret_key_names_are_replaced(key, value):  # OBS-03
    assert redact_obj({key: value}) == {key: "[REDACTED:secret]"}


@pytest.mark.parametrize(
    "key",
    ["max_tokens", "tokens_used", "token_count", "input_tokens", "output_tokens", "tokens",
     "gen_ai.usage.cache_read.input_tokens", "prompt_tokens", "name"],
)  # fmt: skip
def test_count_like_token_keys_are_not_treated_as_secrets(key):
    assert redact_obj({key: 42}) == {key: 42}


# -- properties --------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,_kind", SAMPLES)
def test_redaction_is_idempotent(raw, _kind):  # OBS-03
    once = redact_text(raw)
    assert redact_text(once) == once


def test_redaction_is_idempotent_on_random_mixtures():  # OBS-03
    rng = random.Random(7)
    pieces = [raw for raw, _ in SAMPLES] + PLAIN + [" ", "\n", "-", ".", "@", "[", "]", ":", "/"]
    for _ in range(2_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 8)))
        once = redact_text(text)
        assert redact_text(once) == once, text


def test_json_redaction_is_idempotent():
    text = json.dumps({"a": [EMAIL, ANTHROPIC, {"password": "x"}]})
    once = redact_json_text(text)
    assert redact_json_text(once) == once


ADVERSARIAL = [
    "a",
    "1",
    "1 ",
    "1-",
    "1.",
    "a.",
    "2 ",
    "5.",
    "eyJ",
    "eyJ" + "a" * 20,
    "eyJ" + "a" * 20 + ".",
    "eyJ" + "a" * 20 + "." + "b" * 20 + ".",
    "sk-ant-",
    "sk-ant-aaaaaaaaaaaaaaaa",
    "Bearer ",
    "Bearer a ",
    "a@",
    "a@" + "b" * 30 + ".",
    "a@b.",
    "(415) ",
    "+1 ",
    "255.",
    "://a:",
    "https://a:b",
    "AKIA",
    "Authorization: Basic ",
]


@pytest.mark.parametrize("unit", ADVERSARIAL)
def test_a_long_adversarial_input_completes_quickly(unit):  # OBS-03
    text = unit * (1_000_000 // len(unit))
    start = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - start < 10.0


def test_a_long_run_of_digits_completes_quickly():  # OBS-03
    start = time.perf_counter()
    redact_text("1" * 1_000_000)
    redact_text("5" * 1_000_000)
    assert time.perf_counter() - start < 10.0
