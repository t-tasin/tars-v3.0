"""The metric registry: the only place the names of the metric views appear in Python.

A metric is defined once, as a database view (see the migrations). Clients ask for it by its
public name; anything not listed here is not served, so the endpoint can never be turned into
a way to read some other table or view.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from sqlalchemy import text

from tars.core.db import Database


@dataclass(frozen=True)
class _Metric:
    view: str
    order_by: str
    has_day: bool


_DEFINITIONS: dict[str, _Metric] = {
    "cost_by_line_cycle": _Metric("metric_cost_by_line_cycle", "cycle_start, line", False),
    "cost_by_purpose_day": _Metric(
        "metric_cost_by_purpose_day", "day, purpose, provider, model", True
    ),
    "cache_hit_share": _Metric("metric_cache_hit_share", "day, model", True),
    "ledger_provider_delta": _Metric("metric_ledger_provider_delta", "day, model", True),
    "grounding_rejection": _Metric("metric_grounding_rejection", "day, check_type", True),
    "local_speed": _Metric("metric_local_speed", "day, model", True),
}

# public name -> view name
METRICS: dict[str, str] = {name: m.view for name, m in _DEFINITIONS.items()}


class UnknownMetric(KeyError):
    """The name is not in the registry."""


class NoDayColumn(ValueError):
    """A day filter was given for a metric that is not reported per day."""


async def read_metric(db: Database, name: str, day: date | None = None) -> list[dict[str, Any]]:
    """The rows of one registered metric, optionally for one UTC day."""
    metric = _DEFINITIONS.get(name)
    if metric is None:
        raise UnknownMetric(name)
    if day is not None and not metric.has_day:
        raise NoDayColumn(name)
    # `metric.view` and `metric.order_by` come from the table above, never from the request.
    where = " WHERE day = :day" if day is not None else ""
    statement = text(f"SELECT * FROM {metric.view}{where} ORDER BY {metric.order_by}")
    async with db.session() as session:
        result = await session.execute(statement, {"day": day} if day is not None else {})
        return [dict(row) for row in result.mappings()]
