# sandbox

## Purpose

Isolated environment in which untrusted code is run. `runner.py` starts one locked-down
container per attempt (no capabilities, read-only root, one writable work directory, bounded
CPU, memory, processes and wall clock, a route only to the egress forwarder) and returns the
patch the attempt produced. The image and the network are in `deploy/`; the escape suite in
`tests/escape/` tries to break out and must see every attempt refused.

## Events in

none yet

## Events out

none yet
