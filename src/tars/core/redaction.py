"""Removal of personal data and credentials from text before it is stored or exported.

`redact_text` replaces each match with `[REDACTED:<kind>]`; `redact_obj` applies it to every
string inside dicts, lists and tuples. Both are idempotent: a placeholder contains no
character sequence any rule matches, so redacting twice equals redacting once.

Every pattern is built from bounded quantifiers over character classes that cannot match
each other's separators, so no input makes matching exponential, and the work on any
input is linear in its length times a fixed constant.

This is pattern matching, not understanding. It misses personal data with no fixed shape
(names, street addresses, free-form phone numbers with unusual grouping) and it will
redact some harmless text that resembles a secret (a four-part version number reads as an
IPv4 address; one in ten long digit runs passes the card checksum by chance).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_MAX_DEPTH = 64

_BEARER = re.compile(r"\bBearer[ \t]{1,8}[A-Za-z0-9._~+/=-]{1,2048}", re.IGNORECASE)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{5,2048}\.[A-Za-z0-9_-]{5,2048}\.[A-Za-z0-9_-]{0,2048}")
_ANTHROPIC_KEY = re.compile(r"\bsk-ant-[A-Za-z0-9_-]{1,512}")
_GITHUB_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,255}|github_pat_[A-Za-z0-9_]{20,255})")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_IPV4 = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![\d])"
)
# International: a plus, a country code, then 2-5 separated groups; or a plus and 9-15 digits.
# National: grouped digits with separators, optionally with an area code in parentheses.
# Plain integers (token counts, ids) match neither.
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"\+\d{1,3}(?:[ .-]\(?\d{1,4}\)?){2,5}"
    r"|\+\d{9,15}"
    r"|\(\d{2,4}\)[ .-]?\d{3,4}[ .-]\d{3,4}"
    r"|\d{2,4}[ .-]\d{3,4}[ .-]\d{3,4}"
    r")(?![\w])"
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


def _card_replacement(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return "[REDACTED:card]"
    return match.group(0)


def _placeholder(kind: str) -> Callable[[re.Match[str]], str]:
    return lambda _match: f"[REDACTED:{kind}]"


# Order matters: credentials first (they contain characters other rules would take), then
# addresses, then digit-based rules from most to least specific.
_RULES: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str]], ...] = (
    (_BEARER, _placeholder("bearer")),
    (_JWT, _placeholder("jwt")),
    (_ANTHROPIC_KEY, _placeholder("anthropic_key")),
    (_GITHUB_TOKEN, _placeholder("github_token")),
    (_EMAIL, _placeholder("email")),
    (_CARD, _card_replacement),
    (_IPV4, _placeholder("ipv4")),
    (_PHONE, _placeholder("phone")),
)


def redact_text(text: str) -> str:
    """The text with credentials and personal data replaced by `[REDACTED:<kind>]`."""
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text


def redact_obj(obj: Any) -> Any:
    """A copy of `obj` with every string (and dict key) redacted; other values are kept."""
    return _redact(obj, 0)


def _redact(obj: Any, depth: int) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if depth >= _MAX_DEPTH:
        return "[REDACTED:depth]" if isinstance(obj, dict | list | tuple) else obj
    if isinstance(obj, dict):
        return {_redact(key, depth + 1): _redact(value, depth + 1) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_redact(item, depth + 1) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_redact(item, depth + 1) for item in obj)
    return obj
