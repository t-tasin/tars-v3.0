import json
import re
import time

import pytest

from tars.core.redaction import redact_obj, redact_text

# Samples are assembled at runtime so that no source line looks like a real credential.
ANTHROPIC = "sk" + "-ant-" + "api03-" + "FAKE" * 3
GITHUB = "gh" + "p_" + "a1B2" * 6
GITHUB_PAT = "github" + "_pat_" + "Zz9" * 10
JWT = ".".join(["eyJ" + "a" * 12, "eyJ" + "b" * 12, "c" * 16])
CARD = "4111" + " 1111" * 3
CARD_BAD_LUHN = "4111111111111112"
EMAIL = "jane.doe@example.com"
PHONE = "+1 415 555 0100"

SAMPLES = [
    (f"mail {EMAIL} now", "email"),
    (f"call {PHONE}", "phone"),
    ("call (415) 555-0100", "phone"),
    ("call +14155550100", "phone"),
    (f"key {ANTHROPIC}", "anthropic_key"),
    ("Authorization: Bearer abc.def.ghi", "bearer"),
    (CARD, "card"),
    ("card 4111-1111-1111-1111 ok", "card"),
    (f"token {GITHUB}", "github_token"),
    (f"token {GITHUB_PAT}", "github_token"),
    (f"jwt {JWT}", "jwt"),
    ("from 10.20.30.40 port 80", "ipv4"),
]


@pytest.mark.parametrize("raw,kind", SAMPLES)
def test_redact_text_removes_kind(raw, kind):  # OBS-03
    out = redact_text(raw)
    assert f"[REDACTED:{kind}]" in out


@pytest.mark.parametrize(
    "raw,needle",
    [
        (f"mail {EMAIL} now", EMAIL),
        (f"call {PHONE}", "415 555 0100"),
        (f"key {ANTHROPIC}", "FAKEFAKE"),
        (f"token {GITHUB}", GITHUB),
        (f"token {GITHUB_PAT}", GITHUB_PAT),
        (f"jwt {JWT}", JWT),
        (f"card {CARD}", CARD),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
    ],
)
def test_redact_text_leaves_no_trace_of_the_secret(raw, needle):  # OBS-03
    assert needle not in redact_text(raw)


@pytest.mark.parametrize(
    "plain",
    [
        "tokens_used 12345678",
        "count 123456",
        "version 1.2.3",
        "on 2026-12-01 at 10:11:12",
        "id 123456789012",
        "nothing sensitive here",
        CARD_BAD_LUHN,
        "999.1.1.1 is no address",
    ],
)
def test_redact_text_leaves_ordinary_text_alone(plain):  # OBS-03
    assert redact_text(plain) == plain


def test_redact_text_keeps_the_surrounding_text():  # OBS-03
    assert redact_text(f"a {EMAIL} b") == "a [REDACTED:email] b"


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


def test_redact_obj_passes_non_text_values_through():
    assert redact_obj(5) == 5 and redact_obj(None) is None and redact_obj(1.5) == 1.5


def test_redact_obj_survives_a_self_referencing_structure():
    loop: list = []
    loop.append(loop)
    redact_obj(loop)  # must return rather than recurse forever


@pytest.mark.parametrize("raw,_kind", SAMPLES)
def test_redaction_is_idempotent(raw, _kind):  # OBS-03
    once = redact_text(raw)
    assert redact_text(once) == once


def test_redaction_is_idempotent_on_a_mixture():  # OBS-03
    mixed = " | ".join(raw for raw, _ in SAMPLES)
    once = redact_text(mixed)
    assert redact_text(once) == once and "[REDACTED:" in once


@pytest.mark.parametrize(
    "unit",
    [
        "a",
        "1",
        "1 ",
        "1-",
        "1.",
        "a.",
        "eyJ" + "a" * 20,
        "eyJ" + "a" * 20 + ".",
        "sk-ant-",
        "Bearer ",
        "a@" + "b" * 30 + ".",
        "(415) ",
        "+1 ",
        "255.",
    ],
)
def test_a_long_adversarial_input_completes_quickly(unit):  # OBS-03
    text = unit * (200_000 // len(unit))
    start = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - start < 5.0


def test_a_long_run_of_digits_completes_quickly():  # OBS-03
    start = time.perf_counter()
    redact_text("1" * 200_000)
    assert time.perf_counter() - start < 5.0
    assert re.fullmatch(r"\d+", redact_text("1" * 8))
