"""Removal of personal data and credentials from text before it is stored or exported.

`redact_text` replaces each match with `[REDACTED:<kind>]`; `redact_json_text` does the same
for text that is a JSON object or array and keeps it valid JSON; `redact_obj` applies both to
every string inside nested containers. All three are idempotent: a placeholder contains
nothing any rule matches, so redacting twice equals redacting once.

How it works. Every rule is run against the original text and yields spans; spans are
accepted in rule order, and a span that overlaps an earlier accepted one is dropped. Rule
order is: credentials, addresses, then *protected identifiers* (canonical UUIDs and
standalone 32/40/64-digit hex strings, which are claimed and left untouched), then the
digit-based rules, which therefore never cut into an identifier. Identifiers are not
protected from the credential and email rules: a hex string inside a bearer token or before
an `@` is still redacted.

Linear time. No pattern nests an unbounded or large quantifier inside another, and every
repeated class is disjoint from the separator that follows it, so matching cannot
backtrack catastrophically. Unbounded runs (token bodies) are single character classes,
so an overlong token is redacted in full in linear time. JWTs are found by a scan rather
than a pattern so that a long run of `eyJ` cannot cost quadratic time.

What each kind catches, and what it does not:
  email          ASCII addresses whose last domain label is alphabetic. Not quoted local
                 parts or internationalised domains; not SSH remotes (`git@host:org/repo`).
  phone          `+` plus 8-15 digits with at most one separator between digit groups; in a
                 longer run the leading space-separated units holding 8-15 digits (a number
                 or date after them stays; a run of mostly single digits is left alone),
                 and North American shapes
                 `(ddd) ddd-dddd`, `ddd-ddd-dddd`, `ddd.ddd.dddd`, `ddd ddd dddd` with an
                 optional leading `1`. National formats without a `+` outside North America
                 are NOT caught. Three digit groups shaped `ddd ddd dddd` are false positives.
  ipv4           dotted quads with parts 0-255, unless a version cue (`v`, `version`,
                 `build`, `release`) precedes it or another `.digit` follows. A bare
                 four-part version number with no cue is still a false positive.
  card           13-19 digits, first digit 2-6, passing Luhn, as one run or in 3-6 groups
                 joined consistently by one space or hyphen, or dots in four-digit groups;
                 not adjacent to a word character or hyphen, and not touching a decimal
                 point. About 1 in 10 random long numeric ids starting 2-6 pass Luhn by
                 chance and are false positives; ids starting 1, 7, 8, 9 are never touched.
                 Cards glued directly to other digits are not found.
  bearer         the word, whitespace, and a 16+ character token containing a digit or one
                 of `._~+/=-`; an ordinary word after "bearer" is left alone.
  jwt            `eyJ` header, two further dot-separated segments.
  anthropic_key  `sk-ant-` plus 8+ key characters, anywhere (no left boundary).
  github_token   `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_` plus 20+ characters, `github_pat_` plus
                 20+, anywhere.
  secret         `sk-` plus 20+ key characters (at a word start), AWS access key ids,
                 `Authorization: Basic <base64>`, and the password of `scheme://user:pw@host`
                 (up to the last `@` of the authority).
Not caught: a card number written as a bare JSON number outside a card-like field name, a
card written as a number in exponent notation (`4.1e15`), names, street addresses, any
secret with no recognisable shape and no key name (`redact_obj` replaces the value of a
mapping key named like a credential), and, in raw text, digit-based data glued to the
letter of an escape sequence (`\\n415-555-0100`); text
that is JSON is parsed first, so that case is handled there.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

_MAX_DEPTH = 64
_SECRET = "[REDACTED:secret]"
_CARD_MARK = "[REDACTED:card]"

Span = tuple[int, int, str]  # start, end, kind ("" for a protected identifier)

# -- credential rules ----------------------------------------------------------------------

_TOKEN = r"[A-Za-z0-9._~+/=-]"
# The token must contain a digit or a symbol, so the word "bearer" in prose is left alone.
_BEARER = re.compile(rf"bearer\s+(?=[A-Za-z]*[0-9._~+/=-]){_TOKEN}{{16,}}", re.IGNORECASE)
_ANTHROPIC_KEY = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")
_GITHUB_TOKEN = re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
_GENERIC_SK = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")
_AWS_KEY = re.compile(r"(?:AKIA|ASIA)[A-Z0-9]{16}")
_BASIC = re.compile(
    r"authorization[ \t]*[:=][ \t]*(basic[ \t]+[A-Za-z0-9+/_-]{8,}={0,2})", re.IGNORECASE
)
# The password runs to the last "@" before the end of the authority (/, ?, # or space).
_URL_PASSWORD = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]{1,20}://[^\s/:@?#]{0,256}:([^\s/?#]{1,512})@(?=[^\s/?#])"
)
# `git@host:org/repo.git` is an SSH remote, not an address.
_SSH_TAIL = re.compile(r":[\w.~-]+(?:/[\w.~-]*)+|:[\w.-]*\.git\b")
_EMAIL = re.compile(
    r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,7}"
    r"\.[A-Za-z]{2,24}(?![A-Za-z0-9-])"
)

# -- protected identifiers -----------------------------------------------------------------

_HEX = "0-9a-fA-F"
_IDENTIFIER = re.compile(
    rf"(?<![0-9A-Za-z])(?:[{_HEX}]{{8}}-[{_HEX}]{{4}}-[{_HEX}]{{4}}-[{_HEX}]{{4}}-[{_HEX}]{{12}}"
    rf"|[{_HEX}]{{64}}|[{_HEX}]{{40}}|[{_HEX}]{{32}})(?![0-9A-Za-z])"
)

# -- digit-based rules ---------------------------------------------------------------------

# A run touching a decimal point (`0.539...`, `...5.5`) is a number, not a card.
_CARD_RUN = re.compile(r"(?<![\w-])(?<!\d\.)[2-6]\d{12,18}(?![\w-])(?!\.\d)")
_CARD_GROUPED = {
    sep: re.compile(rf"(?<![\w-])(?=([2-6]\d{{2,5}}(?:{re.escape(sep)}\d{{1,6}}){{2,5}}))")
    for sep in (" ", "-")
}
# Dot-separated cards only in the four-digit layout.
_CARD_GROUPED["."] = re.compile(r"(?<![\w-])(?<!\d\.)(?=([2-6]\d{3}(?:\.\d{4}){2,4}))")
_WORD_OR_HYPHEN = re.compile(r"[\w-]")

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4 = re.compile(rf"(?<![\d.])(?:{_OCTET}\.){{3}}{_OCTET}(?!\.?\d)")
_VERSION_CUE = re.compile(r"(?:\bv|\bversion|\bbuild|\brelease)[ :=_-]{0,2}$", re.IGNORECASE)

# International: a plus and digits with at most one separator between digit groups (and
# optional parentheses); the whole run is one match, accepted only with 8-15 digits.
_PHONE_INTL = re.compile(r"\+\d(?:\)?[ .-]?\(?\d)*\)?(?![\w-])")
_PHONE_NA = re.compile(
    r"(?<![\w+-])(?:1[ .-]?)?(?:\(\d{3}\)[ ]?\d{3}-\d{4}|\d{3}-\d{3}-\d{4}"
    r"|\d{3}\.\d{3}\.\d{4}|\d{3} \d{3} \d{4})(?![\w-])"
)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _is_card_number(digits: str) -> bool:
    """The card rule for a bare run of digits: 13-19 digits, first 2-6, passing Luhn."""
    return (
        digits.isascii()
        and digits.isdigit()
        and 13 <= len(digits) <= 19
        and "2" <= digits[0] <= "6"
        and _luhn_ok(digits)
    )


def _integer_card(obj: Any) -> bool:
    """True for an integer value whose digits satisfy the card rule.

    Integer values are a Python int that is not a bool, an integral finite Decimal, an
    integral float below 2**53, or a JSON number written as digits with an optional leading
    minus and, optionally, a fraction of zeros only. Exponent notation is not examined.
    """
    if isinstance(obj, _Number):
        text = obj.text[1:] if obj.text.startswith("-") else obj.text
        whole, dot, fraction = text.partition(".")
        if dot and (not fraction or fraction.strip("0")):
            return False  # a real fraction (or a malformed one): a quantity, not a card
        return _is_card_number(whole)
    if isinstance(obj, float):
        # An integral float below 2**53 holds its digits exactly; beyond that it cannot.
        if not (math.isfinite(obj) and obj.is_integer() and abs(obj) < 2**53):
            return False
        return _is_card_number(str(abs(int(obj))))
    if isinstance(obj, Decimal):
        # Only an integral, finite value counts; any fractional digit makes it a quantity.
        exponent = obj.as_tuple().exponent
        if not isinstance(exponent, int) or exponent < 0 or obj.adjusted() > 19:
            return False
        return _is_card_number(str(abs(int(obj))))
    if isinstance(obj, int) and not isinstance(obj, bool):
        if abs(obj).bit_length() > 64:  # too long to be a card, and str() could refuse it
            return False
        return _is_card_number(str(abs(obj)))
    return False


def _bounded_after(text: str, end: int) -> bool:
    return end >= len(text) or _WORD_OR_HYPHEN.match(text[end]) is None


def _bearer(text: str) -> Iterator[Span]:
    if "earer" not in text and "EARER" not in text.upper():
        return
    for m in _BEARER.finditer(text):
        yield m.start(), m.end(), "bearer"


def _jwt(text: str) -> Iterator[Span]:
    """`eyJ` header, a dot, a segment, a dot, a (possibly empty) segment; found by scanning.

    After a failed attempt every later `eyJ` inside the same character run fails the same
    way, so the scan resumes after that run: linear time however many `eyJ` it holds.
    """
    segment = re.compile(r"[A-Za-z0-9_-]*")
    pos = 0
    while (start := text.find("eyJ", pos)) != -1:
        header_end = segment.match(text, start).end()
        if header_end - start >= 8 and text.startswith(".", header_end):
            second_end = segment.match(text, header_end + 1).end()
            if second_end - header_end - 1 >= 5 and text.startswith(".", second_end):
                end = segment.match(text, second_end + 1).end()
                yield start, end, "jwt"
                pos = end
                continue
        pos = max(header_end, start + 3)


def _url_password(text: str) -> Iterator[Span]:
    if "://" in text:
        for m in _URL_PASSWORD.finditer(text):
            yield m.start(1), m.end(1), "secret"


def _pattern(
    pattern: re.Pattern[str], kind: str, group: int = 0
) -> Callable[[str], Iterator[Span]]:
    def rule(text: str) -> Iterator[Span]:
        for m in pattern.finditer(text):
            yield m.start(group), m.end(group), kind

    return rule


def _email(text: str) -> Iterator[Span]:
    if "@" in text:
        for m in _EMAIL.finditer(text):
            if _SSH_TAIL.match(text, m.end()) is None:
                yield m.start(), m.end(), "email"


def _identifiers(text: str) -> Iterator[Span]:
    for m in _IDENTIFIER.finditer(text):
        yield m.start(), m.end(), ""


def _card(text: str) -> Iterator[Span]:
    for m in _CARD_RUN.finditer(text):
        if _luhn_ok(m.group(0)):
            yield m.start(), m.end(), "card"
    for sep, pattern in _CARD_GROUPED.items():
        for m in pattern.finditer(text):
            start, candidate = m.start(), m.group(1)
            groups = candidate.split(sep)
            best = None
            digits = 0
            for count, group in enumerate(groups, 1):
                digits += len(group)
                end = start + len(sep.join(groups[:count]))
                if (
                    count >= 3
                    and 13 <= digits <= 19
                    and _bounded_after(text, end)
                    and _luhn_ok("".join(groups[:count]))
                ):
                    best = end
            if best is not None:
                yield start, best, "card"


def _ipv4(text: str) -> Iterator[Span]:
    for m in _IPV4.finditer(text):
        if _VERSION_CUE.search(text[max(0, m.start() - 16) : m.start()]) is None:
            yield m.start(), m.end(), "ipv4"


def _intl_phone_end(run: str) -> int | None:
    """Length of the phone at the head of a `+` run, or None if there is none.

    8-15 digits: the whole run. More: the longest leading space-separated units holding
    8-15 digits (a following number or date stays); but a run of mostly single digits is
    not a phone at all.
    """
    digits = sum(c.isdigit() for c in run)
    if 8 <= digits <= 15:
        return len(run)
    if digits < 16:
        return None
    units = run.split(" ")
    counts = [sum(c.isdigit() for c in unit) for unit in units]
    if sum(1 for n in counts if n == 1) * 2 > len(units):
        return None
    total, best = 0, None
    for index, count in enumerate(counts):
        total += count
        if total > 15:
            break
        if total >= 8:
            best = index
    return None if best is None else len(" ".join(units[: best + 1]))


def _phone(text: str) -> Iterator[Span]:
    if "+" in text:
        for m in _PHONE_INTL.finditer(text):
            length = _intl_phone_end(m.group(0))
            if length is not None:
                yield m.start(), m.start() + length, "phone"
    for m in _PHONE_NA.finditer(text):
        yield m.start(), m.end(), "phone"


# Order is the priority: earlier spans win overlaps.
_RULES: tuple[Callable[[str], Iterator[Span]], ...] = (
    _bearer,
    _jwt,
    _pattern(_ANTHROPIC_KEY, "anthropic_key"),
    _pattern(_GITHUB_TOKEN, "github_token"),
    _pattern(_GENERIC_SK, "secret"),
    _pattern(_AWS_KEY, "secret"),
    _pattern(_BASIC, "secret", group=1),
    _url_password,
    _email,
    _identifiers,
    _card,
    _ipv4,
    _phone,
)


def _max_passes(text: str) -> int:
    """Passes allowed for a text: each pass must redact at least one match (at least eight
    characters), so a text needs fewer than len/8 passes; capped to bound the time."""
    return min(4 + len(text) // 8, 64)


def redact_text(text: str) -> str:
    """The text with credentials and personal data replaced by `[REDACTED:<kind>]`.

    Redaction can change what surrounds a later match (a version cue swallowed into a
    redacted key, say), so passes repeat until the text stops changing; the result is
    therefore a fixed point, which is what makes redacting twice equal redacting once. If
    the pass limit is reached without converging, everything from the first position that
    would still change is replaced by `[REDACTED:overflow]`: the result is never partly raw.
    """
    for _ in range(_max_passes(text)):
        redacted = _redact_once(text)
        if redacted == text:
            return text
        text = redacted
    redacted = _redact_once(text)
    if redacted == text:
        return text
    return text[: len(os.path.commonprefix([text, redacted]))] + "[REDACTED:overflow]"


def _redact_once(text: str) -> str:
    covered = bytearray(len(text))
    accepted: list[Span] = []
    for rule in _RULES:
        for start, end, kind in rule(text):
            if end <= start or covered.find(1, start, end) != -1:
                continue
            covered[start:end] = b"\x01" * (end - start)
            if kind:
                accepted.append((start, end, kind))
    if not accepted:
        return text
    accepted.sort()
    parts: list[str] = []
    last = 0
    for start, end, kind in accepted:
        parts.append(text[last:start])
        parts.append(f"[REDACTED:{kind}]")
        last = end
    parts.append(text[last:])
    return "".join(parts)


class _Number:
    """A JSON number kept as its original text, so it is written back verbatim."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Number) and other.text == self.text

    def __hash__(self) -> int:
        return hash(self.text)


class _Unsafe(Exception):
    """The document cannot be rewritten without changing its meaning."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _Unsafe
        result[key] = value
    return result


def _refuse_constant(_name: str) -> Any:
    raise _Unsafe


def _serialise(obj: Any) -> str:
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, _Number):
        return obj.text
    if obj is True:
        return "true"
    if obj is False:
        return "false"
    if obj is None:
        return "null"
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{_serialise(k)}: {_serialise(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, list):
        return "[" + ", ".join(_serialise(item) for item in obj) + "]"
    return json.dumps(obj)


def redact_json_text(text: str) -> str:
    """Like `redact_text`, but text that is a JSON object or array stays valid JSON.

    Such text is parsed, redacted structurally and written again; numbers keep their
    original text, key order is kept, and unchanged text is returned as it was. If the
    document has duplicate keys, `NaN`/`Infinity`, or does not parse, `redact_text` is
    applied to the raw string instead.
    """
    if text.lstrip()[:1] in ("{", "["):
        try:
            parsed = json.loads(
                text,
                parse_float=_Number,
                parse_int=_Number,
                parse_constant=_refuse_constant,
                object_pairs_hook=_object_without_duplicates,
            )
        except (ValueError, RecursionError, _Unsafe):
            return redact_text(text)
        if isinstance(parsed, dict | list):
            redacted = _redact(parsed, 0)
            return text if redacted == parsed else _serialise(redacted)
    return redact_text(text)


# -- structured values ---------------------------------------------------------------------


def _normal(key: object) -> str:
    """Lower case, without separators or whitespace and without trailing digits."""
    return re.sub(r"[\s._-]", "", str(key).lower()).rstrip("0123456789")


_SECRET_KEY_SUFFIXES = (
    "authorization",
    "password",
    "passwd",
    "passphrase",
    "pwd",
    "secret",
    "secretkey",
    "token",
    "tokens",
    "apikey",
    "accesskey",
    "cookie",
    "setcookie",
    "credential",
    "credentials",
)
# Keys that name a count of tokens, not a token. An exact list: `access_tokens` is a secret.
_COUNT_KEYS = frozenset(
    _normal(name)
    for name in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "max_tokens",
        "max_token",
        "tokens_used",
        "token_count",
        "cache_read_tokens",
        "cache_write_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
)


_COUNT_SUFFIXES = ("tokens", "tokencount", "tokensused", "maxtoken")


def _is_count_number(key: object, value: object) -> bool:
    """A number under a token-count key (`prompt_tokens`, `max_token`, ...): never altered,
    on every path (the JSON path wraps numbers in `_Number`)."""
    try:
        name = _normal(key)
    except Exception:
        return False
    return isinstance(value, bool | int | float | Decimal | _Number) and (
        name in _COUNT_KEYS or name.endswith(_COUNT_SUFFIXES)
    )


def _is_secret_key(key: object, value: object) -> bool:
    try:
        name = _normal(key)
    except Exception:
        return False
    if name in _COUNT_KEYS:
        return False
    # A string under a count-like key still follows the rules.
    if _is_count_number(key, value):
        return False
    if "privatekey" in name:
        return True
    return name.endswith(_SECRET_KEY_SUFFIXES)


def redact_obj(obj: Any) -> Any:
    """A redacted copy of `obj`; the input is not modified.

    Strings (and dict keys) are redacted, JSON-looking strings stay valid JSON. The value
    under a mapping key named like a credential (`password`, `api_key`, `authorization`,
    `*_token`, ...) is replaced whole, whatever its type; count-like keys such as
    `max_tokens` are left alone. Lists, tuples, sets, frozensets and mappings keep their
    type; bytes become redacted text; dataclasses and pydantic models become dicts; any
    other object is converted with `str()` and redacted. `None`, bool and numbers pass
    through, with one exception: under a card-like field name (`CARD_KEY_NAMES`, matched
    on the key's words) an integer, an integral `Decimal` or float (below 2**53), or a JSON
    number with only zeros after the point (also inside a list there) becomes
    `[REDACTED:card]` when its digits pass the card rule. A bare number elsewhere is never
    altered, whatever its digits. Depth is capped.
    """
    return _redact(obj, 0)


def _key(key: object, seen: set[object]) -> object:
    try:
        if isinstance(key, str):
            new: Any = redact_text(key)
        elif key is None or isinstance(key, bool | int | float | Decimal):
            new = key
        else:
            new = redact_text(str(key))
    except Exception:
        new = "[REDACTED:error]"
    unique, n = new, 1
    while unique in seen:
        n += 1
        unique = f"{new}#{n}"
    seen.add(unique)
    return unique


def _redact(obj: Any, depth: int, card: bool = False) -> Any:
    """Never raises: a value that cannot be redacted becomes `[REDACTED:error]`.

    `card` is true for a value (or a list of values) under a card-like field name: only
    there is a bare number checked against the card rule.
    """
    try:
        return _redact_value(obj, depth, card)
    except Exception:
        return "[REDACTED:error]"


# Field names whose bare numbers are checked against the card rule. A key matches when its
# words (split at `_`, `-`, `.`, spaces and lower-to-upper changes), taken from the end, join
# to one of these (the last word may carry a plural `s` or trailing digits: `cards`,
# `card1`, `card_number_2`); so `payment.card` and `cardNumber` match, while `panel`, `company`,
# `card_type` and `discard_count` do not.
CARD_KEY_NAMES = frozenset(
    {
        "card",
        "cardnumber",
        "cardno",
        "cardnum",
        "pan",
        "ccnumber",
        "ccnum",
        "creditcard",
        "debitcard",
        "paymentcard",
        "accountnumber",
        "acctnumber",
        "cards",
        "cardnumbers",
        "ccn",
        "cc",
        "primaryaccountnumber",
        "pannumber",
        "cardpan",
        "giftcard",
        "accountno",
        "acctnum",
        "acctno",
    }
)
_KEY_WORD_BREAK = re.compile(r"[\s._-]+|(?<=[a-z0-9])(?=[A-Z])")


# Members of a card-like field's mapping that carry the number itself (`{"card": {"number": N}}`).
CARD_MEMBER_NAMES = frozenset({"number", "num", "no", "value", "digits"})
_KEY_TAIL = 64  # characters of a key that can matter: the longest listed name is shorter
_KEY_WORDS = 4  # and spans at most this many words


def _is_card_key(key: object) -> bool:
    """Work is bounded by the key's last `_KEY_TAIL` characters, whatever its length."""
    try:
        text = str(key)
        words = [w.lower() for w in _KEY_WORD_BREAK.split(text[-_KEY_TAIL:]) if w]
        if len(text) > _KEY_TAIL:
            words = words[1:]  # the first word of the tail may be cut short
        while words and words[-1].isdigit():
            words.pop()  # `card_number_2`
        words = words[-_KEY_WORDS:]
        if not words:
            return False
        last = words[-1].rstrip("0123456789")  # `card1`
        endings = {last, last.removesuffix("s")}
        return any(
            "".join(words[i:-1]) + ending in CARD_KEY_NAMES
            for i in range(len(words))
            for ending in endings
        )
    except Exception:
        return False


def _is_card_member(key: object) -> bool:
    try:
        return re.sub(r"[\s._-]+", "", str(key)[:64]).lower() in CARD_MEMBER_NAMES
    except Exception:
        return False


def _mapping_value(key: object, value: Any, depth: int, card: bool) -> Any:
    if _is_secret_key(key, value):
        return _SECRET
    # Under a card-like field, its mapping's obvious number members inherit the flag
    # (one level only: a mapping under such a member is not flagged).
    inherited = card and _is_card_member(key) and not isinstance(value, Mapping)
    return _redact(value, depth + 1, inherited or _is_card_key(key))


def _is_header_list(obj: list | tuple) -> bool:
    """A list OF pairs, every pair a two-item list or tuple led by a string."""
    return bool(obj) and all(
        isinstance(item, list | tuple) and len(item) == 2 and isinstance(item[0], str)
        for item in obj
    )


def _redact_header(pair: list | tuple, depth: int, card: bool) -> Any:
    if _is_secret_key(pair[0], pair[1]):
        return type(pair)((redact_text(pair[0]), _SECRET))
    if card or _is_card_key(pair[0]):
        return type(pair)((_redact(pair[0], depth + 1), _redact(pair[1], depth + 1, True)))
    return _redact(pair, depth, card)


def _redact_value(obj: Any, depth: int, card: bool) -> Any:
    if isinstance(obj, str):
        return redact_json_text(obj)
    if card and _integer_card(obj):
        return _CARD_MARK
    if obj is None or isinstance(obj, bool | int | float | Decimal | _Number):
        return obj
    if isinstance(obj, bytes | bytearray):
        return redact_json_text(bytes(obj).decode("utf-8", errors="replace"))
    if depth >= _MAX_DEPTH:
        return "[REDACTED:depth]"
    if isinstance(obj, Mapping):
        seen: set[object] = set()
        return {_key(k, seen): _mapping_value(k, v, depth, card) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        if _is_header_list(obj):
            items = [_redact_header(item, depth + 1, card) for item in obj]
        else:
            items = [_redact(item, depth + 1, card) for item in obj]
        return items if isinstance(obj, list) else tuple(items)
    if isinstance(obj, set | frozenset):
        items = [_redact(item, depth + 1, card) for item in obj]
        try:
            return type(obj)(items)
        except TypeError:  # a redacted item (a dict, say) cannot be a set member
            try:
                return sorted(items, key=repr)
            except Exception:
                return items
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        return _redact(fields, depth + 1, card)
    if isinstance(obj, BaseModel):
        return _redact(obj.model_dump(), depth + 1, card)
    return redact_text(str(obj))
