"""Records what agents and services did, so runs can be inspected afterwards."""

from tars.tracing.current import current_trace_id

__all__ = ["current_trace_id"]
