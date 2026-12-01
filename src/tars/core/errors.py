"""How a failure is described outside the code that caught it.

Exception messages can carry secrets or private content, so stored rows, event payloads
and logs describe a failure by its class name only. Every site that records a failure
goes through `describe_error`, so redaction can later be added in this one place.
"""

from __future__ import annotations


def describe_error(exc: BaseException) -> str:
    """A description of the failure that is safe to store, publish and log."""
    return type(exc).__name__
