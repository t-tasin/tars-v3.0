import re
from datetime import UTC
from uuid import UUID

import pytest
from pydantic import ValidationError

from tars.core.events import Event
from tars.core.models import EventRow


def test_event_defaults():
    event = Event(type="system.demo", source="tester", payload={"a": 1})

    assert isinstance(event.id, UUID)
    assert event.v == 1
    assert event.run_id is None
    assert re.fullmatch(r"[0-9a-f]{32}", event.trace_id)
    assert event.created_at.tzinfo is not None and event.created_at.utcoffset().total_seconds() == 0
    assert event.created_at.tzinfo == UTC
    assert event.payload == {"a": 1}


def test_event_default_trace_ids_are_distinct():
    first = Event(type="a.b", source="s", payload={})
    second = Event(type="a.b", source="s", payload={})

    assert first.trace_id != second.trace_id


@pytest.mark.parametrize("bad", ["a", "A" * 32, "g" * 32, "a" * 33])
def test_event_rejects_trace_id_that_is_not_32_lowercase_hex(bad):
    with pytest.raises(ValidationError):
        Event(type="a.b", source="s", payload={}, trace_id=bad)


def test_event_field_names_match_orm_row_except_the_sequence():
    event_fields = set(Event.model_fields)
    row_columns = {c.name for c in EventRow.__table__.columns}

    assert event_fields == row_columns - {"seq"}


def test_event_json_roundtrip():
    event = Event(type="system.demo", source="tester", payload={"x": 1}, run_id=UUID(int=7))

    restored = Event.model_validate_json(event.model_dump_json())

    assert restored == event


async def test_orm_insert_populates_seq_without_a_refresh(db):  # CORE-04
    event = Event(type="t.x", source="test", payload={})
    async with db.session() as session:
        row = EventRow(
            id=event.id,
            type=event.type,
            source=event.source,
            payload=event.payload,
            trace_id=event.trace_id,
        )
        session.add(row)
        await session.flush()
        first = row.seq
        await session.commit()

    assert isinstance(first, int) and first > 0


def test_event_trace_id_defaults_to_the_current_span(tracer):  # OBS-02
    with tracer.start_as_current_span("work") as span:
        event = Event(type="a.b", source="s", payload={})

    assert event.trace_id == format(span.get_span_context().trace_id, "032x")


def test_event_trace_id_falls_back_to_a_valid_id_without_a_span():  # OBS-02
    event = Event(type="a.b", source="s", payload={})

    assert re.fullmatch(r"[0-9a-f]{32}", event.trace_id)
