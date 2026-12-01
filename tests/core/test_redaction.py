import json
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha1, sha256
from uuid import UUID

import pytest
from pydantic import BaseModel

from tars.core import redaction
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
    ("Bearer\n" + "t" * 19 + "1", "bearer"),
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
        "Bearer " + "t" * (length - 1) + "1",
        "sk" + "-ant-" + "k" * length,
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
    "bearer responsibilities",
    "bearer extraordinarilylongword",
    "at " + EPOCH_MS,
    "ts " + CARD_LEADING_ONE,
    "id " + "9" * 19,
    CARD_BAD_LUHN,
    "999.1.1.1 is no address",
    "pi 3.141592653589793",
    "risk-management-framework-2024-final",
    "https://example.org/users/@alice",
    "clone git@github.example.org:org/repo.git now",
    "git@host.example.org:team/project",
    "+1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7",
    "0.5392234688708106",
    "7.1234567890123456",
    "total 123456789012345.123456 usd",
    "a 5392234688708106.5 b",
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
    "sk" + "-ant-",
    "sk" + "-ant-" + "a" * 16,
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


# -- decimals, JSON fidelity, chains, refinements ------------------------------------------------


def test_float_reprs_and_decimal_strings_are_never_altered():  # OBS-03
    rng = random.Random(99)
    for _ in range(200_000):
        text = repr(rng.random())
        assert redact_text(text) == text, text
    for _ in range(200_000):
        value = Decimal(rng.randrange(10**18)) / Decimal(10**6)
        text = f"{value:.6f}"
        assert redact_text(text) == text, text


def test_a_four_digit_dotted_card_is_still_redacted_next_to_decimals():
    assert redact_text("n 0.5 " + CARD_DOT) == "n 0.5 [REDACTED:card]"


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1.10, "b": 1e5, "c": 123456789012345678901234567890, "d": 1E+2}',
        '{"z": 1, "a": 2, "m": [3, 2, 1]}',
        '{"name": "h\u00e9llo w\u00f6rld \u4e2d\u6587", "n": 0.50}',
        '{"huge": 1e400, "tiny": 1e-400}',
    ],
)
def test_json_numbers_keys_and_text_survive_redaction_unchanged(text):
    doc = text[:-1] + f', "mail": "{EMAIL}"' + "}"

    out = redact_json_text(doc)

    assert EMAIL not in out and "[REDACTED:email]" in out
    json.loads(out)  # valid
    for fragment in ("1.10", "1e5", "123456789012345678901234567890", "1E+2", "1e400", "0.50"):
        assert (fragment in out) == (fragment in doc)
    base = json.loads(out, parse_float=str, parse_int=str)
    original = json.loads(doc, parse_float=str, parse_int=str)
    assert list(base) == list(original)
    assert {k: v for k, v in base.items() if k != "mail"} == {
        k: v for k, v in original.items() if k != "mail"
    }


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1, "a": "' + EMAIL + '"}',
        '{"a": NaN, "m": "' + EMAIL + '"}',
        '{"a": [Infinity], "m": "' + EMAIL + '"}',
    ],
)
def test_json_with_duplicate_keys_or_nonfinite_constants_falls_back_to_text(text):
    out = redact_json_text(text)
    assert EMAIL not in out and "[REDACTED:email]" in out
    assert out == redact_text(text)


def test_json_output_is_valid_when_redaction_touches_escapes():
    doc = json.dumps({"m": "line\n" + EMAIL + '"quoted"'})
    assert json.loads(redact_json_text(doc))


GLUE = {
    "email": EMAIL,
    "phone": "+14155550100",
    "anthropic_key": ANTHROPIC,
    "github_token": GITHUB,
    "jwt": JWT,
    "secret": AWS,
    "bearer": "Bearer " + "tok1" * 6,
}


@pytest.mark.parametrize("kind", sorted(GLUE))
@pytest.mark.parametrize("count", [2, 6, 30])
def test_glued_matches_are_all_redacted_and_stable(kind, count):  # OBS-03
    for glue in ("", " ", "\n", ","):
        text = glue.join([GLUE[kind]] * count)
        once = redact_text(text)
        assert redact_text(once) == once
        assert once.count("[REDACTED:") >= 1
    if kind in ("phone", "anthropic_key", "github_token", "jwt"):
        once = redact_text("".join([GLUE[kind]] * count) + "1")
        assert redact_text(once) == once


def test_chained_phone_numbers_are_fully_redacted_and_stable():  # OBS-03
    text = "+14155550100" * 6 + "1"

    once = redact_text(text)

    assert "4155550100" not in once and redact_text(once) == once


def test_a_non_converging_input_is_never_returned_partly_raw(monkeypatch):
    import tars.core.redaction as module

    def peel_one(text):  # a stand-in rule that changes one character per pass
        return text.replace("x", "y", 1)

    monkeypatch.setattr(module, "_redact_once", peel_one)
    monkeypatch.setattr(module, "_max_passes", lambda text: 2)

    assert redact_text("xxxx") == "yy[REDACTED:overflow]"
    assert redact_text("xx") == "yy"


def test_overlong_digit_chains_stay_linear():
    start = time.perf_counter()
    redact_text(("+14155550100" * 60_000) + "1")
    assert time.perf_counter() - start < 10.0


def test_bearer_needs_a_digit_or_a_token_symbol():
    assert redact_text("bearer " + "a" * 20) == "bearer " + "a" * 20
    assert redact_text("bearer " + "a" * 19 + "7") == "[REDACTED:bearer]"
    assert redact_text("bearer " + "a" * 10 + "." + "b" * 9) == "[REDACTED:bearer]"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("postgres://u:" + "p@ss" + "@host/db", "postgres://u:[REDACTED:secret]@host/db"),
        (
            "https://u:" + "pw" + "@host.example.org?x=1",
            "https://u:[REDACTED:secret]@host.example.org?x=1",
        ),
        ("https://u:" + "a:b@c" + "@host/p@q", "https://u:[REDACTED:secret]@host/p@q"),
    ],
)
def test_url_password_runs_to_the_last_at_sign_of_the_authority(url, expected):
    assert redact_text(url) == expected


def test_an_ssh_style_address_is_not_an_email_but_a_real_one_still_is():
    assert redact_text("git@host.example.org:org/repo.git") == "git@host.example.org:org/repo.git"
    assert redact_text("mail a.b@example.com: thanks") == "mail [REDACTED:email]: thanks"


def test_an_overlong_run_of_single_digits_after_a_plus_is_all_or_nothing():
    run = "+1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7"
    assert redact_text(run) == run
    assert redact_text("+1 2 3 4 5 6 7 8") == "[REDACTED:phone]"


@pytest.mark.parametrize(
    "key",
    ["secret_key", "secretkey", "private_key", "private_key_pem", "passphrase", "pwd",
     "Password ", " password", "password1", "access_tokens", "refresh_tokens", "x-api-key"],
)  # fmt: skip
def test_more_credential_key_names_are_replaced(key):
    assert redact_obj({key: "value"}) == {key: "[REDACTED:secret]"}


@pytest.mark.parametrize(
    "key",
    ["input_tokens", "output_tokens", "total_tokens", "max_tokens", "max_token", "tokens_used",
     "token_count", "cache_read_tokens", "cache_write_tokens", "cache_creation_input_tokens",
     "cache_read_input_tokens"],
)  # fmt: skip
def test_exact_count_keys_keep_even_string_values(key):
    assert redact_obj({key: "42"}) == {key: "42"}


def test_header_pairs_have_their_second_item_replaced():
    headers = [("Authorization", "Basic abc"), ["X-Api-Key", "k"], ("Accept", "text/html")]
    assert redact_obj({"headers": headers}) == {
        "headers": [
            ("Authorization", "[REDACTED:secret]"),
            ["X-Api-Key", "[REDACTED:secret]"],
            ("Accept", "text/html"),
        ]
    }


# -- redact_obj never raises -----------------------------------------------------------------


@dataclass(frozen=True)
class _Frozen:
    note: str


class _BadStr:
    def __str__(self) -> str:
        raise RuntimeError("no str")

    def __repr__(self) -> str:
        raise RuntimeError("no repr")


def _random_value(rng: random.Random, depth: int):
    secret = f"x {ANTHROPIC}"
    leaves = [
        lambda: secret,
        lambda: secret.encode(),
        lambda: bytearray(secret.encode()),
        lambda: ValueError(secret),
        lambda: _Frozen(secret),
        lambda: _Box(secret, 1),
        lambda: _Model(note=secret),
        lambda: Decimal("1.5"),
        lambda: None,
        lambda: 3,
        lambda: _BadStr(),
        lambda: _Odd(),
    ]
    if depth <= 0:
        return rng.choice(leaves)()
    kind = rng.randrange(7)
    items = [_random_value(rng, depth - 1) for _ in range(rng.randint(0, 3))]
    if kind == 0:
        return {rng.choice(["a", "b", secret, ("t", secret), _Frozen(secret), 5]): v for v in items}
    if kind == 1:
        return items
    if kind == 2:
        return tuple(items)
    if kind == 3:
        return set_of(items)
    if kind == 4:
        return frozenset(set_of(items))
    return rng.choice(leaves)()


def set_of(items):
    out = set()
    for item in items:
        try:
            out.add(item)
        except TypeError:
            out.add(repr(type(item)))
    return out


def test_redact_obj_never_raises_and_never_leaks_on_random_mixtures():  # OBS-03
    rng = random.Random(5)
    for _ in range(3_000):
        value = _random_value(rng, rng.randint(0, 4))
        out = redact_obj(value)
        assert "FAKEFAKE" not in repr(out)


def test_a_frozenset_of_frozen_dataclasses_becomes_a_sorted_list():
    out = redact_obj({"s": frozenset({_Frozen(ANTHROPIC), _Frozen("b")})})
    assert isinstance(out["s"], list) and "FAKEFAKE" not in repr(out)
    assert out == redact_obj({"s": frozenset({_Frozen("b"), _Frozen(ANTHROPIC)})})


def test_tuple_and_object_keys_fall_back_to_redacted_text():
    out = redact_obj({("a", ANTHROPIC): 1, _Frozen(ANTHROPIC): 2, _BadStr(): 3})
    assert "FAKEFAKE" not in repr(out) and len(out) == 3


def test_a_leaf_whose_conversion_fails_becomes_the_error_marker():
    assert redact_obj({"x": _BadStr()}) == {"x": "[REDACTED:error]"}


# -- counts, phones followed by numbers, pairs, URL userinfo -------------------------------------

USAGE = {
    "prompt_tokens": 12,
    "completion_tokens": 5,
    "tokens": 7,
    "num_tokens": 3,
    "input_tokens": 4,
}
USAGE_NAMES = {
    "gen_ai.usage.input_tokens": 9,
    "gen_ai.usage.output_tokens": 8,
    "gen_ai.usage.cache_read.input_tokens": 7,
    "gen_ai.usage.cache_creation.input_tokens": 6,
    "total_tokens": 1.5,
    "max_token": 3,
    "token_count": Decimal("2"),
    "tokens_used": 5,
}


def test_usage_counts_survive_as_an_object():
    assert redact_obj({"usage": USAGE}) == {"usage": USAGE}
    assert redact_obj(USAGE_NAMES) == USAGE_NAMES


def test_usage_counts_survive_as_json_text():
    text = json.dumps({"usage": USAGE})
    assert redact_json_text(text) == text
    assert json.loads(redact_json_text(json.dumps({"usage": USAGE, "to": EMAIL})))["usage"] == USAGE
    wide = '{"usage":{"prompt_tokens":12,"completion_tokens":5,"tokens":7,"num_tokens":3}}'
    assert redact_json_text(wide) == wide
    assert json.loads(redact_json_text(json.dumps(USAGE_NAMES | {"m": EMAIL}, default=str)))


def test_a_secret_under_a_token_key_is_redacted_on_the_object_and_json_paths():  # OBS-03
    secrets = {"access_tokens": "abc123", "refresh_tokens": ["abc123"], "password": 1234}
    marker = "[REDACTED:secret]"

    assert redact_obj(secrets) == dict.fromkeys(secrets, marker)
    out = json.loads(redact_json_text(json.dumps(secrets)))
    assert out == dict.fromkeys(secrets, marker)


@pytest.mark.parametrize(
    "text",
    [
        "+14155550100 12345",
        "call +14155550100 2026-12-01 ok",
        "+44 20 7946 0958 2024",
        "row: +14155550100 123456 items",
    ],
)
def test_a_phone_followed_by_a_number_is_still_redacted(text):  # OBS-03
    out = redact_text(text)
    assert "[REDACTED:phone]" in out
    assert "4155550100" not in out and "7946" not in out
    assert redact_text(out) == out


def test_the_trailing_number_or_date_is_preserved_where_it_is_separate():
    assert redact_text("call +14155550100 2026-12-01 ok") == "call [REDACTED:phone] 2026-12-01 ok"
    assert redact_text("row: +14155550100 123456 items") == "row: [REDACTED:phone] 123456 items"
    assert redact_text("+14155550100 12345") == "[REDACTED:phone] 12345"
    assert redact_text("+44 20 7946 0958 2024") == "[REDACTED:phone] 2024"


def test_chained_phones_stay_linear_at_several_sizes():
    for megabytes in (1, 2):
        text = "+14155550100" * (megabytes * 1_000_000 // 12) + "1"
        start = time.perf_counter()
        out = redact_text(text)
        assert time.perf_counter() - start < 10.0 and "4155550100" not in out


def test_a_flat_two_item_list_is_not_a_header_pair():
    assert redact_obj(["password", "email"]) == ["password", "email"]
    assert redact_obj({"x": ("authorization", "basic")}) == {"x": ("authorization", "basic")}


def test_a_list_of_pairs_is_a_header_list_and_a_mixed_list_is_not():
    pairs = [("Authorization", "Basic abc"), ["Accept", "text"]]
    assert redact_obj(pairs) == [("Authorization", "[REDACTED:secret]"), ["Accept", "text"]]
    mixed = [("Authorization", "x"), "plain"]
    assert redact_obj(mixed) == mixed


def test_a_url_with_an_empty_user_has_its_password_redacted():
    out = redact_text("redis://:" + "pw123456" + "@host:6379/0")
    assert out == "redis://:[REDACTED:secret]@host:6379/0"


def _card_digits(prefix: str = "4", length: int = 16) -> str:
    """A checksum-valid digit string built at runtime (never a literal in the source)."""
    body = prefix + "7" * (length - len(prefix) - 1)
    for check in "0123456789":
        if _luhn_valid(body + check):
            return body + check
    raise AssertionError("unreachable")


def _luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char) * (2 if index % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


CARD_MARK = "[REDACTED:card]"


CARD_KEYS = (
    "card",
    "card_number",
    "cardNumber",
    "payment.card",
    "pan",
    "PAN",
    "billing_pan",
    "cc-number",
    "credit card",
    "creditCard",
    "account_number",
    "acctNumber",
    "cards",
    "card_numbers",
    "ccn",
    "cc",
    "card1",
    "card_number_2",
    "primary_account_number",
    "Cards",
    "pan_number",
    "card_pan",
    "gift_card",
    "account_no",
    "acct_num",
    "acct_no",
)
OTHER_KEYS = (
    "id",
    "order_id",
    "prompt_tokens",
    "timestamp_ms",
    "panel",
    "company",
    "card_type",
    "cardholder_name",
    "discard_count",
    "account",
    "access",
    "success",
    "process",
    "cards_type",
)


def _forms(digits: str):
    """The same integral number as int, float, Decimal (objects) with its JSON literal."""
    return (
        (int(digits), digits),
        (float(digits), digits + ".0"),
        (Decimal(digits), digits),
        (float(digits), digits + ".000"),
    )


@pytest.mark.parametrize("key", CARD_KEYS)
def test_a_card_number_under_a_card_like_key_is_redacted(key):  # OBS-03
    digits = _card_digits()
    for value, literal in _forms(digits):
        assert redact_obj({key: value}) == {key: CARD_MARK}
        assert redact_obj({"billing": {key: value}}) == {"billing": {key: CARD_MARK}}
        assert redact_obj({key: [value, value]}) == {key: [CARD_MARK, CARD_MARK]}
        out = redact_json_text(f'{{"{key}": {literal}}}')
        assert json.loads(out) == {key: CARD_MARK}
        nested = redact_json_text(f'{{"a": {{"{key}": [{literal}]}}, "n": 2}}')
        assert json.loads(nested) == {"a": {key: [CARD_MARK]}, "n": 2}
    assert redact_obj({key: -int(digits)}) == {key: CARD_MARK}


@pytest.mark.parametrize("key", OTHER_KEYS)
def test_the_same_number_under_any_other_key_is_unchanged(key):  # OBS-03
    digits = _card_digits()
    for value, literal in _forms(digits):
        assert redact_obj({key: value}) == {key: value}
        assert redact_json_text(f'{{"{key}": {literal}}}') == f'{{"{key}": {literal}}}'


def test_a_bare_card_like_number_is_unchanged_at_top_level_and_in_lists():  # OBS-03
    digits = _card_digits()
    for value, literal in _forms(digits):
        assert redact_obj(value) == value
        assert redact_obj([value, (value,)]) == [value, (value,)]
        assert redact_obj({"items": [value]}) == {"items": [value]}
        assert redact_obj({"card": {"inner": value}}) == {"card": {"inner": value}}
        text = f"[{literal}, [{literal}]]"
        assert redact_json_text(text) == text


def test_numbers_that_are_not_cards_are_unchanged_even_under_card_keys():  # OBS-03
    for value in (
        int(_card_digits("1", 13)),  # first digit 1
        int(_card_digits("4", 12)),  # too short
        int(_card_digits("4", 20)),  # too long
        12345,
        -7,
        1.5,
        1234.5,
        0.1,
        1e15,
        12.0,
        1796000000.0,
        float(_card_digits("1", 13)),
        float(_card_digits("4", 19)),  # beyond 2**53
        Decimal("1234.50"),
        Decimal("0.000001"),
        Decimal(_card_digits() + ".5"),
        Decimal("NaN"),
        True,
        False,
        None,
    ):
        result = redact_obj({"card": value, "pan": [value]})
        assert repr(result) == repr({"card": value, "pan": [value]})
    # a digit string with a wrong checksum
    digits = _card_digits()
    bad = digits[:-1] + str((int(digits[-1]) + 1) % 10)
    assert redact_obj({"card": int(bad)}) == {"card": int(bad)}
    for text in (
        f'{{"card": {digits}e0}}',
        f'{{"card": {digits}.5}}',
        '{"card": 1e15}',
        '{"card": 1234.5}',
    ):
        assert redact_json_text(text) == text


def test_text_under_a_card_key_follows_the_text_rules():  # OBS-03
    digits = _card_digits()
    assert redact_obj({"card": digits}) == {"card": CARD_MARK}
    assert redact_obj({"note": f"paid with {digits}"}) == {"note": f"paid with {CARD_MARK}"}


def _samples(kind: str, rng: random.Random):
    if kind == "sixteen":
        return int(str(rng.randint(2, 6)) + "".join(rng.choice("0123456789") for _ in range(15)))
    if kind == "mixed":
        length = rng.randint(13, 19)
        first = str(rng.randint(2, 6))
        return int(first + "".join(rng.choice("0123456789") for _ in range(length - 1)))
    if kind == "id63":
        return rng.getrandbits(63)
    low = int(datetime(2033, 1, 1, tzinfo=UTC).timestamp() * 1000)
    high = int(datetime(2040, 12, 31, tzinfo=UTC).timestamp() * 1000)
    ms = rng.randint(low, high)
    if kind in ("epoch_ms", "epoch_ms_float"):
        return ms if kind == "epoch_ms" else float(ms)
    ns = ms * 10**6 + rng.randint(0, 10**6 - 1)
    return ns if kind == "epoch_ns" else float(ns)


@pytest.mark.parametrize(
    "kind", ["sixteen", "mixed", "id63", "epoch_ms", "epoch_ms_float", "epoch_ns", "epoch_ns_float"]
)
def test_ids_and_timestamps_are_never_altered_outside_card_keys(kind):  # OBS-03
    rng = random.Random(f"numbers-{kind}")
    altered = 0
    for _ in range(50_000):
        value = _samples(kind, rng)
        text = json.dumps({"value": value})
        if (
            redact_obj(value) != value
            or redact_obj({"value": value}) != {"value": value}
            or redact_json_text(text) != text
        ):
            altered += 1
    assert altered == 0


def test_the_card_flag_reaches_sets_tuples_and_lists_under_a_card_key():  # OBS-03
    digits = _card_digits()
    number = int(digits)
    assert redact_obj({"card": {number}}) == {"card": {CARD_MARK}}
    assert redact_obj({"card": frozenset({number})}) == {"card": frozenset({CARD_MARK})}
    assert redact_obj({"card": (number,)}) == {"card": (CARD_MARK,)}
    assert redact_obj({"card": [number, [number]]}) == {"card": [CARD_MARK, [CARD_MARK]]}
    assert redact_obj({"other": {number}}) == {"other": {number}}


def test_a_header_pair_led_by_a_card_key_has_its_second_item_checked():  # OBS-03
    digits = _card_digits()
    number = int(digits)
    assert redact_obj([("card_number", number), ("order_id", number)]) == [
        ("card_number", CARD_MARK),
        ("order_id", number),
    ]
    assert redact_obj([["pan", number], ["id", number]]) == [["pan", CARD_MARK], ["id", number]]
    text = f'[["card_number", {digits}], ["order_id", {digits}]]'
    assert json.loads(redact_json_text(text)) == [
        ["card_number", CARD_MARK],
        ["order_id", int(digits)],
    ]
    nested = f'{{"headers": [["cc", {digits}.0], ["x", {digits}]]}}'
    assert json.loads(redact_json_text(nested)) == {
        "headers": [["cc", CARD_MARK], ["x", int(digits)]]
    }


def test_cc_numbers_are_checked_and_cc_text_follows_the_text_rules():  # OBS-03
    number = int(_card_digits())
    note = "someone at " + "jane" + "@" + "example.org as text"
    assert redact_obj({"cc": number}) == {"cc": CARD_MARK}
    assert redact_obj({"cc": note}) == {"cc": "someone at [REDACTED:email] as text"}


def _best_time(fn, runs: int = 5) -> float:
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def test_card_key_matching_is_bounded_for_huge_keys():  # OBS-03
    big = "word_" * 200_000 + "card"
    assert len(big) > 1_000_000
    assert redaction._is_card_key(big)
    assert not redaction._is_card_key("word_" * 200_000 + "other")
    assert not redaction._is_card_key("x" * 1_000_000 + "card")  # one long word, not `card`
    assert _best_time(lambda: redaction._is_card_key(big)) < 0.05
    assert redact_obj({big: int(_card_digits())}) == {big: CARD_MARK}


def test_card_key_matching_cost_does_not_grow_with_key_length():  # OBS-03
    small = "word_" * 6_400 + "card"
    big = "word_" * 200_000 + "card"
    t_small = _best_time(lambda: redaction._is_card_key(small))
    t_big = _best_time(lambda: redaction._is_card_key(big))
    # Linear growth would be a factor of about 31; bounded work stays near 1.
    assert t_big < 8 * max(t_small, 2e-5)


def test_the_card_flag_survives_lists_of_pairs_under_a_card_key():  # OBS-03
    digits = _card_digits()
    number = int(digits)
    assert redact_obj({"card": [["visa", number]]}) == {"card": [["visa", CARD_MARK]]}
    assert redact_obj({"card": (("visa", number),)}) == {"card": (("visa", CARD_MARK),)}
    assert redact_obj({"card": [[("visa", [number])]]}) == {"card": [[("visa", [CARD_MARK])]]}
    assert redact_obj({"other": [["visa", number]]}) == {"other": [["visa", number]]}
    out = redact_json_text(f'{{"card": [["visa", {digits}], ["mc", [{digits}]]]}}')
    assert json.loads(out) == {"card": [["visa", CARD_MARK], ["mc", [CARD_MARK]]]}
    out = redact_json_text(f'{{"other": [["visa", {digits}]]}}')
    assert json.loads(out) == {"other": [["visa", number]]}


def test_a_card_mapping_flags_only_its_obvious_number_members():  # OBS-03
    number = int(_card_digits())
    got = redact_obj({"card": {"number": number, "id": number, "exp_year": 2031}})
    assert got == {"card": {"number": CARD_MARK, "id": number, "exp_year": 2031}}
    assert redact_obj({"payment": {"card": {"num": number}}}) == {
        "payment": {"card": {"num": CARD_MARK}}
    }
    assert redact_obj({"order": {"number": number}}) == {"order": {"number": number}}
    for name in ("no", "value", "digits", "Number", "card-number"):
        assert redact_obj({"card": {name: number}}) == {"card": {name: CARD_MARK}}
    for name in ("last4", "brand", "exp_month", "cvv"):
        assert redact_obj({"card": {name: number}}) == {"card": {name: number}}
    # no deeper inheritance
    deep = {"card": {"number": {"value": number}, "meta": {"number": number}}}
    assert redact_obj(deep) == deep
    text = f'{{"card": {{"number": {number}, "id": {number}}}}}'
    assert json.loads(redact_json_text(text)) == {"card": {"number": CARD_MARK, "id": number}}
