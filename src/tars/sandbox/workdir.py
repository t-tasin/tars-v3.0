"""Make a checkout writable by the sandbox user without root, and check that it is.

The attempt container runs as SANDBOX_UID:SANDBOX_GID with the checkout bind-mounted. On Linux
a bind mount keeps the host's owners and modes, so that user can create files in a directory
others may write to but cannot change a file the host user owns with mode 0644. (Docker Desktop
and similar file sharing map owners loosely and hide this.)

`prepare_work_dir` is for the caller, before an attempt: it opens up the modes inside a checkout
for "others", which includes the sandbox user. That makes the files writable by every local
user who can reach them, so it refuses unless the checkout's parent directory belongs to this
user and nobody else may enter it (mode 0700).

`check_work_dir` is what `run_attempt` calls first: it refuses a checkout in which the sandbox
user, judged by owners and mode bits alone, could not change something.

Both walk the tree the way the snapshot does: descriptor-relative, never through a link,
never into the git directory or a name a file system could treat as one, and within the
snapshot's caps on entries, directories, depth and time (read when called).
"""

import os
import stat
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tars.sandbox import snapshot as limits
from tars.sandbox.snapshot import (
    DIR_FLAGS,
    FILE_FLAGS,
    SandboxWorkDirError,
    SkippedPath,
    is_git_like,
)

__all__ = ["SANDBOX_GID", "SANDBOX_UID", "check_work_dir", "prepare_work_dir"]

SANDBOX_UID = 10001
SANDBOX_GID = 10001
# How many offending paths a refusal names; the rest are counted.
NAMED_IN_ERROR = 5
PARENT_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC


def writable_by_sandbox(uid: int, gid: int, mode: int, *, is_dir: bool) -> bool:
    """Whether the sandbox user may change an entry, judged the way the kernel picks the class
    of mode bits: the owner's bits if it owns the entry, else the group's bits if the entry's
    group is SANDBOX_GID, else the others' bits. A file needs read and write (to be edited), a
    directory read, write and search. Supplementary groups are not considered (the image gives
    the user none), nor are ACLs or a remapped user namespace: this may refuse an entry that
    would in fact have been writable, never the other way round."""
    if uid == SANDBOX_UID:
        bits = (mode >> 6) & 0o7
    elif gid == SANDBOX_GID:
        bits = (mode >> 3) & 0o7
    else:
        bits = mode & 0o7
    need = 0o7 if is_dir else 0o6
    return bits & need == need


@dataclass(frozen=True)
class _Entry:
    dfd: int  # the directory that holds it
    name: str
    path: str  # relative to the checkout
    st: os.stat_result  # never through a link
    fd: int | None  # for a directory that was entered: its descriptor, open during the visit
    problem: str  # why a directory was not entered or an entry was left alone, else ''


def _open_checkout(path: Path) -> tuple[int, int]:
    """Descriptors of the checkout's parent and of the checkout itself. The path must be
    absolute and hold no `..`; the checkout itself must not be a link (links in the parent's
    path are the caller's own and are followed)."""
    text = str(path)
    if not path.is_absolute() or ".." in path.parts or "\0" in text or path.name in ("", "."):
        raise SandboxWorkDirError("the work directory must be given as a plain absolute path")
    try:
        parent = os.open(path.parent, PARENT_OPEN_FLAGS)
    except OSError as e:
        raise SandboxWorkDirError("the work directory's parent cannot be opened") from e
    try:
        top = os.open(path.name, DIR_FLAGS, dir_fd=parent)
    except OSError as e:
        os.close(parent)
        raise SandboxWorkDirError(
            "the work directory cannot be opened as a directory without following a link"
        ) from e
    return parent, top


def _entries(top: int) -> Iterator[_Entry]:
    """Every entry below `top`, a directory before its contents. Links and special files are
    yielded, never followed or opened. A git-like name is neither yielded nor entered. An entry
    on another file system (a mount point) is yielded with a problem and not entered."""
    root = os.fstat(top)
    deadline = time.monotonic() + limits.SNAPSHOT_TIMEOUT_S
    counts = {"entries": 0, "dirs": 0}

    def walk(dfd: int, rel: str, depth: int) -> Iterator[_Entry]:
        if depth > limits.MAX_DEPTH:
            raise SandboxWorkDirError("work directory is nested too deeply")
        counts["dirs"] += 1
        if counts["dirs"] > limits.MAX_DIRS:
            raise SandboxWorkDirError("work directory holds too many directories")
        with os.scandir(dfd) as it:
            while (item := next(it, None)) is not None:
                counts["entries"] += 1
                if counts["entries"] > limits.MAX_ENTRIES:
                    raise SandboxWorkDirError("work directory holds too many entries")
                if time.monotonic() >= deadline:
                    raise SandboxWorkDirError("walking the work directory took too much time")
                name = item.name
                if is_git_like(name):
                    continue
                path = f"{rel}/{name}" if rel else name
                st = item.stat(follow_symlinks=False)
                if st.st_dev != root.st_dev and not stat.S_ISLNK(st.st_mode):
                    yield _Entry(dfd, name, path, st, None, "on another file system")
                    continue
                if not stat.S_ISDIR(st.st_mode):
                    yield _Entry(dfd, name, path, st, None, "")
                    continue
                try:
                    fd = os.open(name, DIR_FLAGS, dir_fd=dfd)
                except OSError as e:
                    why = f"cannot open ({os.strerror(e.errno or 0)})"
                    yield _Entry(dfd, name, path, st, None, why)
                    continue
                try:
                    opened = os.fstat(fd)
                    if (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino):
                        yield _Entry(dfd, name, path, st, None, "changed while being read")
                        continue
                    yield _Entry(dfd, name, path, opened, fd, "")
                    yield from walk(fd, path, depth + 1)
                finally:
                    os.close(fd)

    yield from walk(top, "", 0)


def _opened_up(mode: int, is_dir: bool) -> int:
    """Others get read and write, and search or execute on a directory or where the owner
    has execute. Nothing else changes."""
    extra = 0o006 | (0o001 if is_dir or mode & stat.S_IXUSR else 0)
    return stat.S_IMODE(mode) | extra


def _chmod_file(entry: _Entry) -> str:
    """Open up one regular file through its own descriptor; returns a problem or ''."""
    if entry.st.st_nlink > 1:
        return "has other hard links (one may be outside the checkout); not changed"
    if entry.st.st_mode & (stat.S_ISUID | stat.S_ISGID):
        return "set-user or set-group id; not changed"
    try:
        fd = os.open(entry.name, FILE_FLAGS | os.O_NOCTTY, dir_fd=entry.dfd)
    except OSError as e:
        return f"cannot open ({os.strerror(e.errno or 0)})"
    try:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) != (entry.st.st_dev, entry.st.st_ino) or st.st_nlink > 1:
            return "changed while being read; not changed"
        os.fchmod(fd, _opened_up(st.st_mode, False))
    except OSError as e:
        return f"cannot change mode ({os.strerror(e.errno or 0)})"
    finally:
        os.close(fd)
    return ""


def _chmod_dir(fd: int) -> str:
    try:
        os.fchmod(fd, _opened_up(os.fstat(fd).st_mode, True))
    except OSError as e:
        return f"cannot change mode ({os.strerror(e.errno or 0)})"
    return ""


def prepare_work_dir(path: Path) -> list[SkippedPath]:
    """Make an existing checkout writable by the sandbox user, without root.

    Refuses (`SandboxWorkDirError`, nothing changed) unless `path` is a plain absolute path to
    a real directory whose parent belongs to the current user and is closed to group and
    others (mode 0700): the files become writable by "others", and that parent is what keeps
    other local users out. Then every directory gets o+rwx and every regular file o+rw (and
    o+x where the owner has u+x); group and owner bits are left alone.

    Left as they are, never opened: the checkout's git directory and anything with a git-like
    name (the attempt has no need to write them and the host never reads them back), links
    (never followed, so nothing outside the checkout is reached through one), and directories
    on another file system. Left as they are and reported: special files, set-id files, files
    with more than one hard link (the other name may be outside the checkout), and what cannot
    be opened or changed. The list returned holds what was reported (bounded like the
    snapshot's skipped list); an empty list means everything was opened up.
    """
    parent, top = _open_checkout(path)
    try:
        st = os.fstat(parent)
        if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise SandboxWorkDirError(
                "the work directory's parent must belong to this user and be closed to group "
                "and others (mode 0700), because the files inside become writable by others"
            )
        problems: list[SkippedPath] = []
        dropped = 0

        def report(where: str, reason: str) -> None:
            nonlocal dropped
            if len(problems) < limits.MAX_SKIPPED:
                problems.append(SkippedPath(where, reason))
            else:
                dropped += 1

        if problem := _chmod_dir(top):
            report("", problem)
        try:
            for entry in _entries(top):
                kind = entry.st.st_mode
                if entry.problem:
                    report(entry.path, f"{entry.problem}; not changed")
                elif entry.fd is not None:
                    if problem := _chmod_dir(entry.fd):
                        report(entry.path, problem)
                elif stat.S_ISREG(kind):
                    if problem := _chmod_file(entry):
                        report(entry.path, problem)
                elif not stat.S_ISLNK(kind):
                    report(entry.path, "special file; not changed")
        except OSError as e:
            raise SandboxWorkDirError(
                f"the work directory cannot be read ({os.strerror(e.errno or 0)})"
            ) from e
        if dropped:
            problems.append(SkippedPath("", f"{dropped} further paths are not listed"))
        return problems
    finally:
        os.close(top)
        os.close(parent)


def check_work_dir(path: Path) -> None:
    """Refuse (`SandboxWorkDirError`) a work directory in which the sandbox user could not
    change something: the directory itself, or an existing directory or regular file in it,
    judged by `writable_by_sandbox`. A directory that cannot be looked into is refused too.
    Links and special files are not judged (a link's own mode means nothing, and the attempt
    may replace either if their directory is writable); nor is the git directory, which the
    attempt does not need to write."""
    parent, top = _open_checkout(path)
    try:
        os.close(parent)
        root = os.fstat(top)
        bad: list[str] = []
        count = 0

        def refuse(where: str) -> None:
            nonlocal count
            count += 1
            if len(bad) < NAMED_IN_ERROR:
                bad.append(where)

        if not writable_by_sandbox(root.st_uid, root.st_gid, root.st_mode, is_dir=True):
            refuse(".")
        try:
            for entry in _entries(top):
                kind = entry.st.st_mode
                if entry.problem:
                    refuse(f"{entry.path} ({entry.problem})")
                elif stat.S_ISDIR(kind) or stat.S_ISREG(kind):
                    is_dir = stat.S_ISDIR(kind)
                    if not writable_by_sandbox(
                        entry.st.st_uid, entry.st.st_gid, kind, is_dir=is_dir
                    ):
                        refuse(entry.path)
        except OSError as e:
            raise SandboxWorkDirError(
                f"the work directory cannot be read ({os.strerror(e.errno or 0)})"
            ) from e
        if count:
            names = ", ".join(repr(b) for b in bad)
            more = f" and {count - len(bad)} more" if count > len(bad) else ""
            raise SandboxWorkDirError(
                f"the sandbox user (uid {SANDBOX_UID}) could not change {count} entries of the "
                f"work directory, judged by owner and mode: {names}{more}. Run prepare_work_dir "
                "on the checkout first (its parent must be mode 0700), or give the entries to "
                f"uid {SANDBOX_UID}"
            )
    finally:
        os.close(top)
