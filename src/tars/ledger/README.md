# ledger

## Purpose

Records the cost of every model call so spend can be measured against the budget, and makes overspending impossible: money is reserved against the cycle and a budget line, with the hard stop checked, in one transaction before any paid call, and settled to the actual cost afterwards.

## Events in

none yet

## Events out

- `alert.raised` (kinds `orphaned_reservation`, `settlement_exceeded_reservation`): identifiers and amounts only.
