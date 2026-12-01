# gateway

## Purpose

The single entry point for model calls; no other component calls a model provider directly.

## Events in

none yet

## Events out

- `llm.call_recorded`: one per provider attempt, with identifiers, token counts, the cost and
  model names only.
