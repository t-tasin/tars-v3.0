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
                 parts or internationalised domains; a local part over 64 characters glued
                 to a longer junk prefix is cut at 64.
  phone          `+` country code with 8-15 digits in total (spaces, hyphens, dots,
                 parentheses), and North American shapes `(ddd) ddd-dddd`, `ddd-ddd-dddd`,
                 `ddd.ddd.dddd`, `ddd ddd dddd`, with an optional leading `1`. National
                 formats without a `+` outside North America are NOT caught. Three groups
                 of digits shaped like `ddd ddd dddd` in other text are false positives.
  ipv4           dotted quads with parts 0-255, unless a version cue (`v`, `version`,
                 `build`, `release`) precedes it or another `.digit` follows. A bare
                 four-part version number with no cue is still a false positive.
  card           13-19 digits, first digit 2-6, passing Luhn, as one run or in 3-6 groups
                 joined consistently by one space, hyphen or dot, not adjacent to a word
                 character or hyphen. About 1 in 10 random digit runs starting 2-6 pass Luhn
                 by chance, so long numeric ids starting 2-6 can be false positives; ids
                 starting 1, 7, 8, 9 (epoch times among them) are never touched.
  bearer         the word followed by whitespace and a token of 16+ characters.
  jwt            `eyJ` header, two further dot-separated segments.
  anthropic_key  `sk-ant-` plus 8+ key characters, anywhere (no left boundary).
  github_token   `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_` plus 20+ characters, `github_pat_` plus
                 20+, anywhere.
  secret         `sk-` plus 20+ key characters (at a word start), AWS access key ids,
                 `Authorization: Basic <base64>`, and the password of `scheme://user:pw@host`.
Not caught: names, street addresses, any secret with no recognisable shape and no key name
(`redact_obj` does replace the value of a mapping key named like a credential), and, in raw
text, digit-based data glued to the letter of an escape sequence (`\\n415-555-0100`); text
that is JSON is parsed first, so that case is handled there.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable, Iterator, Mapping
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

_MAX_DEPTH = 64
_MAX_PASSES = 4
_SECRET = "[REDACTED:secret]"

Span = tuple[int, int, str]  # start, end, kind ("" for a protected identifier)

# -- credential rules ----------------------------------------------------------------------

_TOKEN = r"[A-Za-z0-9._~+/=-]"
_BEARER = re.compile(rf"bearer\s+{_TOKEN}{{16,}}", re.IGNORECASE)
_ANTHROPIC_KEY = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")
_GITHUB_TOKEN = re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
_GENERIC_SK = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")
_AWS_KEY = re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")
_BASIC = re.compile(
    r"authorization[ \t]*[:=][ \t]*(basic[ \t]+[A-Za-z0-9+/_-]{8,}={0,2})", re.IGNORECASE
)
_URL_PASSWORD = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]{1,20}://[^\s/:@]{1,256}:([^\s/@]{1,256})@(?=[^\s/@])"
)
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

_CARD_RUN = re.compile(r"(?<![\w-])[2-6]\d{12,18}(?![\w-])")
_CARD_GROUPED = {
    sep: re.compile(rf"(?<![\w-])(?=([2-6]\d{{2,5}}(?:{re.escape(sep)}\d{{1,6}}){{2,5}}))")
    for sep in (" ", "-", ".")
}
_WORD_OR_HYPHEN = re.compile(r"[\w-]")

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4 = re.compile(rf"(?<![\d.])(?:{_OCTET}\.){{3}}{_OCTET}(?!\.?\d)")
_VERSION_CUE = re.compile(r"(?:\bv|\bversion|\bbuild|\brelease)[ :=_-]{0,2}$", re.IGNORECASE)

_PHONE = re.compile(
    r"(?<![\w+-])(?:"
    r"\+\d(?:[ .()-]{0,2}\d){7,14}"
    r"|(?:1[ .-]?)?(?:\(\d{3}\)[ ]?\d{3}-\d{4}|\d{3}-\d{3}-\d{4}|\d{3}\.\d{3}\.\d{4}"
    r"|\d{3} \d{3} \d{4})"
    r")(?![\w-])"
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


def _phone(text: str) -> Iterator[Span]:
    for m in _PHONE.finditer(text):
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
    _pattern(_URL_PASSWORD, "secret", group=1),
    _email,
    _identifiers,
    _card,
    _ipv4,
    _phone,
)


def redact_text(text: str) -> str:
    """The text with credentials and personal data replaced by `[REDACTED:<kind>]`.

    Redaction can change what surrounds a later match (a version cue swallowed into a
    redacted key, say), so passes repeat until the text stops changing; the result is
    therefore a fixed point, which is what makes redacting twice equal redacting once.
    """
    for _ in range(_MAX_PASSES):
        redacted = _redact_once(text)
        if redacted == text:
            break
        text = redacted
    return text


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


def redact_json_text(text: str) -> str:
    """Like `redact_text`, but text that is a JSON object or array stays valid JSON.

    Such text is parsed, redacted structurally and serialised again (unchanged text is
    returned as it was). Anything else, or text that does not parse, gets `redact_text`.
    """
    stripped = text.lstrip()
    if stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            return redact_text(text)
        if isinstance(parsed, dict | list):
            redacted = _redact(parsed, 0)
            if redacted == parsed:
                return text
            return json.dumps(redacted, ensure_ascii=False)
    return redact_text(text)


# -- structured values ---------------------------------------------------------------------

_SECRET_KEY_SUFFIXES = (
    "authorization",
    "password",
    "passwd",
    "secret",
    "token",
    "apikey",
    "accesskey",
    "privatekey",
    "cookie",
    "setcookie",
    "credential",
    "credentials",
)
_COUNT_KEY_SUFFIXES = ("tokens", "tokencount", "tokensused", "maxtokens")


def _is_secret_key(key: object) -> bool:
    name = re.sub(r"[-_]", "", str(key).lower())
    if name.endswith(_COUNT_KEY_SUFFIXES):
        return False
    return name.endswith(_SECRET_KEY_SUFFIXES)


def redact_obj(obj: Any) -> Any:
    """A redacted copy of `obj`; the input is not modified.

    Strings (and dict keys) are redacted, JSON-looking strings stay valid JSON. The value
    under a mapping key named like a credential (`password`, `api_key`, `authorization`,
    `*_token`, ...) is replaced whole, whatever its type; count-like keys such as
    `max_tokens` are left alone. Lists, tuples, sets, frozensets and mappings keep their
    type; bytes become redacted text; dataclasses and pydantic models become dicts; any
    other object is converted with `str()` and redacted. `None`, bool, int, float and
    `Decimal` pass through. Depth is capped.
    """
    return _redact(obj, 0)


def _key(key: object, seen: set[object]) -> object:
    new = redact_text(key) if isinstance(key, str) else _redact(key, _MAX_DEPTH - 1)
    if isinstance(new, dict | list | set):
        new = str(new)
    unique, n = new, 1
    while unique in seen:
        n += 1
        unique = f"{new}#{n}"
    seen.add(unique)
    return unique


def _redact(obj: Any, depth: int) -> Any:
    if isinstance(obj, str):
        return redact_json_text(obj)
    if obj is None or isinstance(obj, bool | int | float | Decimal):
        return obj
    if isinstance(obj, bytes | bytearray):
        return redact_json_text(bytes(obj).decode("utf-8", errors="replace"))
    if depth >= _MAX_DEPTH:
        return "[REDACTED:depth]"
    if isinstance(obj, Mapping):
        seen: set[object] = set()
        return {
            _key(k, seen): _SECRET if _is_secret_key(k) else _redact(v, depth + 1)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact(item, depth + 1) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_redact(item, depth + 1) for item in obj)
    if isinstance(obj, set | frozenset):
        return type(obj)(_redact(item, depth + 1) for item in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        return _redact(fields, depth + 1)
    if isinstance(obj, BaseModel):
        return _redact(obj.model_dump(), depth + 1)
    try:
        return redact_text(str(obj))
    except Exception:  # an object whose own __str__ fails
        return "[REDACTED:unprintable]"
