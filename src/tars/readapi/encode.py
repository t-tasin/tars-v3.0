"""How every payload leaves the read API: JSON-safe, then redacted.

Money (`Decimal`) is written as a decimal string, never as a float, so no digit is lost.
Timestamps are timezone-aware UTC in ISO 8601.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from fastapi import Response

from tars.core.redaction import redact_obj


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return format(obj, "f")
    if isinstance(obj, datetime):
        return (obj if obj.tzinfo else obj.replace(tzinfo=UTC)).astimezone(UTC).isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, UUID):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set | frozenset):
        return [to_jsonable(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    """The redacted JSON text of `obj`."""
    return json.dumps(redact_obj(to_jsonable(obj)), separators=(",", ":"), allow_nan=False)


def json_response(obj: Any, status_code: int = 200) -> Response:
    return Response(dumps(obj), status_code=status_code, media_type="application/json")
