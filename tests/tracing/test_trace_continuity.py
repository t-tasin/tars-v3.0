import asyncio
import re

from opentelemetry.trace import NoOpTracer

from tars.tracing import current_trace_id
from tars.tracing.current import ensure_trace_id

HEX32 = re.compile(r"[0-9a-f]{32}")


def test_inside_a_scope_without_a_provider_every_call_returns_the_same_id():
    with ensure_trace_id() as held:
        assert HEX32.fullmatch(held)
        assert current_trace_id() == held == current_trace_id()


def test_the_held_id_is_dropped_when_the_scope_ends():
    with ensure_trace_id() as held:
        pass

    assert current_trace_id() != held


def test_a_nested_scope_shares_the_outer_id_and_restores_it():
    with ensure_trace_id() as outer:
        with ensure_trace_id() as inner:
            assert inner == outer
        assert current_trace_id() == outer


def test_with_a_recording_span_the_scope_yields_the_span_id(tracer):
    with tracer.start_as_current_span("s") as span, ensure_trace_id() as held:
        expected = format(span.get_span_context().trace_id, "032x")
        assert held == expected == current_trace_id()


def test_a_non_recording_span_does_not_hide_the_held_id():
    with NoOpTracer().start_as_current_span("s"), ensure_trace_id() as held:
        assert current_trace_id() == held


async def test_concurrent_tasks_hold_separate_ids():
    ready = asyncio.Event()

    async def worker():
        with ensure_trace_id() as held:
            ready.set()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert current_trace_id() == held
            return held

    async def other():
        await ready.wait()
        with ensure_trace_id() as held:
            await asyncio.sleep(0)
            assert current_trace_id() == held
            return held

    first, second = await asyncio.gather(worker(), other())

    assert first != second
