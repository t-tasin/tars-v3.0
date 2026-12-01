# core

## Purpose

Shared foundations used by every other component: configuration, identifiers and common types.

## Events in

none yet

## Events out

none yet

## Delivery

Jobs are delivered at least once. A job claimed but not finished within the visibility
timeout (15 minutes by default) is put back on the queue, up to a maximum number of
attempts (3 by default), after which it is marked failed as abandoned. Executors must
therefore be safe to run twice for the same job. Redis only wakes workers and the
dispatcher; PostgreSQL holds every job and event and is the only source of truth.

## Event ordering

An event with a lower `seq` is always committed before one with a higher `seq`. Every insert
into `events` goes through `EventBus.publish`, which holds an advisory lock from before the
insert until commit, so a reader that walks `seq` with a cursor never skips an event. Redis
carries only the sequence number, as a wake-up signal.
