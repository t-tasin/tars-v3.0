# sandbox

## Purpose

Isolated environment in which untrusted code is run. `runner.py` starts one locked-down
container per attempt (no capabilities, read-only root, one writable work directory, bounded
CPU, memory, processes and wall clock, a route only to the egress forwarder) and returns the
patch the attempt produced. The container runs as uid 10001: `prepare_work_dir` (in
`workdir.py`) makes a caller's checkout writable by that user without root, leaving entries
that look private alone, and an attempt over a checkout that user could not change is refused
before anything starts. The checkout must be a full clone: a linked worktree or a submodule
checkout, whose `.git` is a file, is refused. `remove_work_dir` removes a work directory
afterwards, including what the attempt created as uid 10001; it refuses a path that does not
look like a prepared work directory, or that holds a mount point. The image and the network are
in `deploy/`; the escape suite in `tests/escape/` tries to break out and must see every attempt
refused.

## Events in

none yet

## Events out

none yet
