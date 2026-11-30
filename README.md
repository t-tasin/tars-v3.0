# TARS v3

A small, self-hosted agent platform and two products built on it, run on
commodity hardware with a fixed monthly model budget.

- **AtlasDesk Autopilot** turns production error reports from a real web
  application into reviewed draft pull requests: cluster, triage, find the
  root cause, write a failing test, fix in a sandbox, verify, and stop at a
  draft for a person to merge.
- **Trader** is a small, heavily guarded stock-trading agent. A model only
  forecasts; code builds the portfolio, enforces the limits and places the
  orders. It is reported with honest measures: limit breaches, forecast
  calibration, return against an index fund with an uncertainty range, and
  cost per decision.

The point of the project is the engineering around the models: evaluation,
cost control, grounding and verification, guard rails and measurement.

## Status

Phase 0, bring-up. No application code yet.

## Safety

This system never merges or deploys code by itself, and never trades real
money without the owner enabling it after written exit tests have passed.
Nothing here is financial advice.
