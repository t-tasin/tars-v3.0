"""Make a checkout writable by the sandbox user without root, and check that it is.

The attempt container runs as SANDBOX_UID:SANDBOX_GID with the checkout bind-mounted. On Linux
a bind mount keeps the host's owners and modes, so that user can create files in a directory
others may write to but cannot change a file the host user owns with mode 0644. (Docker Desktop
and similar file sharing map owners loosely and hide this.)

`prepare_work_dir` is for the caller, before an attempt. It only adds write for "others" (which
includes the sandbox user) where others can already read: an entry its owner closed to others
looks private (a `.env`, a key) and is left exactly as it is and reported. The files it opens
become writable by every local user who can reach them, so it refuses unless the checkout's
parent directory belongs to this user and nobody else may enter it (mode 0700).

`check_work_dir` is what `run_attempt` calls first: it refuses a checkout in which the sandbox
user, judged by owners and mode bits, could not read and change something. Passing it is
necessary, not sufficient: see `writable_by_sandbox` for what is not judged.

Both walk the tree the way the snapshot does: descriptor-relative, never through a link,
never into the git directory or a name a file system could treat as one, and within the
snapshot's caps on entries, directories, depth and time (read when called).

Accepted limits. A file with more than one hard link is never prepared (another name for it
may be outside the checkout), so the check always refuses it. The walk follows the
descriptors it opened, so a process with the caller's own rights that renames a directory
out of the tree, or moves something into it, while the walk runs can get modes changed on
what it moved; such a process could change those modes itself.
"""

import os
import re
import stat
import time
from collections.abc import Callable, Iterator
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

__all__ = [
    "SANDBOX_GID",
    "SANDBOX_UID",
    "check_caller",
    "check_checkout_path",
    "check_removable_work_dir",
    "check_work_dir",
    "prepare_work_dir",
    "remove_tree",
]

SANDBOX_UID = 10001
SANDBOX_GID = 10001
# How many offending paths a refusal names; the rest are counted.
NAMED_IN_ERROR = 5
PARENT_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
# The kernel's list of this process's mounts (Linux); the most of it that is read.
MOUNTINFO = "/proc/self/mountinfo"
MAX_MOUNTINFO_BYTES = 4 * 1024 * 1024


def _sandbox_bits(uid: int, gid: int, mode: int) -> int:
    """The class of mode bits the kernel applies to the sandbox user: the owner's bits if it
    owns the entry, else the group's bits if the entry's group is SANDBOX_GID, else the
    others' bits."""
    if uid == SANDBOX_UID:
        return (mode >> 6) & 0o7
    if gid == SANDBOX_GID:
        return (mode >> 3) & 0o7
    return mode & 0o7


def readable_by_sandbox(uid: int, gid: int, mode: int, *, is_dir: bool) -> bool:
    """Read for a file; read and search for a directory (see `_sandbox_bits`)."""
    need = 0o5 if is_dir else 0o4
    return _sandbox_bits(uid, gid, mode) & need == need


def writable_by_sandbox(uid: int, gid: int, mode: int, *, is_dir: bool) -> bool:
    """Whether the mode bits let the sandbox user change an entry: read and write for a file
    (to edit it), read, write and search for a directory, in the class `_sandbox_bits` picks.

    This judges owner, group and mode bits only. It does not see ACLs (a named-user entry can
    deny uid 10001 what the others bits allow), immutable or append-only flags, read-only
    mounts, security labels, supplementary groups, or a user namespace that maps uid 10001 to
    someone else. Any of these can make the answer wrong in either direction, so a True here
    is necessary for the attempt to change the entry, not sufficient."""
    need = 0o7 if is_dir else 0o6
    return _sandbox_bits(uid, gid, mode) & need == need


def _others_can_read(mode: int, is_dir: bool) -> bool:
    """Others may read a file, or read and search a directory. Group bits do not count: a file
    readable by its group but not by others is closed to others."""
    need = 0o005 if is_dir else 0o004
    return mode & need == need


@dataclass(frozen=True)
class _Entry:
    dfd: int  # the directory that holds it
    name: str
    path: str  # relative to the checkout
    st: os.stat_result  # never through a link
    parent: os.stat_result  # the directory that holds it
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


def check_caller() -> None:
    """Refuse (`SandboxWorkDirError`) when this process runs as the sandbox user. The owner's
    bits would then apply to the attempt for every entry the caller owns, private ones
    included, and no mode could keep it out of them."""
    if os.geteuid() == SANDBOX_UID:
        raise SandboxWorkDirError(
            f"this process runs as uid {SANDBOX_UID}, the user attempts run as, so they would "
            "own its files, private ones included; the host service must not run as that user"
        )


PRIVATE = "private"  # the problem of a directory the walk was told not to enter


def _device(fd: int) -> int:
    return os.fstat(fd).st_dev


def check_checkout_path(path: Path) -> None:
    """Raise `SandboxWorkDirError` unless `path` is a plain absolute path (no `..`) to a real
    directory that is not itself a link; the rule every helper here applies."""
    parent, top = _open_checkout(path)
    os.close(top)
    os.close(parent)


def _entries(top: int, may_enter: Callable[[os.stat_result], bool]) -> Iterator[_Entry]:
    """Every entry below `top`, a directory before its contents. Links and special files are
    yielded, never followed or opened. A git-like name is neither yielded nor entered. An entry
    on another file system (a mount point) is yielded with a problem and not entered, and so is
    a directory `may_enter` refuses (problem PRIVATE)."""
    root_dev = _device(top)
    deadline = time.monotonic() + limits.SNAPSHOT_TIMEOUT_S
    counts = {"entries": 0, "dirs": 0}

    def walk(dfd: int, rel: str, depth: int) -> Iterator[_Entry]:
        if depth > limits.MAX_DEPTH:
            raise SandboxWorkDirError("work directory is nested too deeply")
        counts["dirs"] += 1
        if counts["dirs"] > limits.MAX_DIRS:
            raise SandboxWorkDirError("work directory holds too many directories")
        here = os.fstat(dfd)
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

                def entry(st: os.stat_result, fd: int | None, problem: str) -> _Entry:
                    return _Entry(dfd, name, path, st, here, fd, problem)  # noqa: B023

                if st.st_dev != root_dev and not stat.S_ISLNK(st.st_mode):
                    yield entry(st, None, "on another file system")
                    continue
                if not stat.S_ISDIR(st.st_mode):
                    yield entry(st, None, "")
                    continue
                if not may_enter(st):
                    yield entry(st, None, PRIVATE)
                    continue
                try:
                    fd = os.open(name, DIR_FLAGS, dir_fd=dfd)
                except OSError as e:
                    yield entry(st, None, f"cannot open ({os.strerror(e.errno or 0)})")
                    continue
                try:
                    opened = os.fstat(fd)
                    if (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino):
                        yield entry(st, None, "changed while being read")
                        continue
                    yield entry(opened, fd, "")
                    yield from walk(fd, path, depth + 1)
                finally:
                    os.close(fd)

    yield from walk(top, "", 0)


CLOSED_TO_OTHERS = "others cannot read it, so it looks private; not changed"


def _opened_up(mode: int, is_dir: bool) -> int:
    """For an entry others can already read: others also get write, and search or execute on
    a directory or where the owner has execute. Nothing else changes."""
    extra = 0o006 | (0o001 if is_dir or mode & stat.S_IXUSR else 0)
    return stat.S_IMODE(mode) | extra


def _chmod_file(entry: _Entry) -> str:
    """Open up one regular file through its own descriptor; returns a problem or ''."""
    if entry.st.st_nlink > 1:
        return "has other hard links (one may be outside the checkout); not changed"
    if entry.st.st_mode & (stat.S_ISUID | stat.S_ISGID):
        return "set-user or set-group id; not changed"
    if not _others_can_read(entry.st.st_mode, False):
        return CLOSED_TO_OTHERS
    try:
        fd = os.open(entry.name, FILE_FLAGS | os.O_NOCTTY, dir_fd=entry.dfd)
    except OSError as e:
        return f"cannot open ({os.strerror(e.errno or 0)})"
    try:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) != (entry.st.st_dev, entry.st.st_ino) or st.st_nlink > 1:
            return "changed while being read; not changed"
        if not _others_can_read(st.st_mode, False):
            return CLOSED_TO_OTHERS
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


def _require_private_parent(parent: int, why: str) -> None:
    st = os.fstat(parent)
    if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
        raise SandboxWorkDirError(
            "the work directory's parent must belong to this user and be closed to group and "
            f"others (mode 0700), {why}"
        )


def prepare_work_dir(path: Path) -> list[SkippedPath]:
    """Make an existing checkout writable by the sandbox user, without root, where its owner
    already lets others read.

    Refuses (`SandboxWorkDirError`, nothing changed) unless `path` is a plain absolute path to
    a real directory whose parent belongs to the current user and is closed to group and
    others (mode 0700): the files become writable by "others", and that parent is what keeps
    other local users out. Then every directory others can read and search gets o+w, and every
    regular file others can read gets o+w (and o+x where the owner has u+x); nothing else
    changes. A cap or the deadline hit partway raises after some modes were already changed.

    Left as they are and reported: a file others cannot read, and a directory others cannot
    read and search (it is not entered either). Readable by the group but not by others counts
    as closed. These look private and are not handed to the code that runs in the sandbox; the
    check before an attempt then refuses them, so the caller removes them from the work
    directory or opens them deliberately. Also left and reported: special files, set-id files,
    files with more than one hard link (the other name may be outside the checkout; such a
    file is therefore always refused by the check), entries on another file system, and what
    cannot be opened or changed.

    Left as they are, never opened and not reported: the checkout's git directory and anything
    with a git-like name (the attempt has no need to write them and the host never reads them
    back), and links (never followed, so nothing outside the checkout is reached through one).
    The list returned holds what was reported (bounded like the snapshot's skipped list); an
    empty list means everything was prepared. A caller running as the sandbox user is refused
    (`check_caller`).
    """
    check_caller()
    parent, top = _open_checkout(path)
    try:
        _require_private_parent(parent, "because the files inside become writable by others")
        problems: list[SkippedPath] = []
        dropped = 0

        def report(where: str, reason: str) -> None:
            nonlocal dropped
            if len(problems) < limits.MAX_SKIPPED:
                problems.append(SkippedPath(where, reason))
            else:
                dropped += 1

        if not _others_can_read(os.fstat(top).st_mode, True):
            report("", CLOSED_TO_OTHERS)
            return problems
        if problem := _chmod_dir(top):
            report("", problem)
        try:
            for entry in _entries(top, lambda st: _others_can_read(st.st_mode, True)):
                kind = entry.st.st_mode
                if entry.problem == PRIVATE:
                    report(entry.path, CLOSED_TO_OTHERS)
                elif entry.problem:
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


def _sticky_blocks(entry: _Entry) -> bool:
    """In a sticky directory that uid 10001 does not own, it cannot remove or rename an entry
    it does not own."""
    return bool(
        entry.parent.st_mode & stat.S_ISVTX
        and entry.parent.st_uid != SANDBOX_UID
        and entry.st.st_uid != SANDBOX_UID
    )


def check_work_dir(path: Path) -> None:
    """Refuse (`SandboxWorkDirError`) a work directory in which the sandbox user could not
    read and change something, judged by owners and mode bits (`writable_by_sandbox`): the
    directory itself, or an existing directory or regular file in it. Refused too: an entry in
    a sticky directory that uid 10001 could edit but not remove or rename, a directory the
    host cannot look into, an entry on another file system. An entry the sandbox user cannot
    even read looks private and is named separately: it should be removed from the work
    directory, or opened deliberately; `prepare_work_dir` leaves such entries alone.

    Not judged: links and special files (a link's own mode means nothing, and the attempt may
    replace either if their directory is writable), the git directory (the attempt does not
    need to write it), and everything mode bits do not show (see `writable_by_sandbox`). A
    passed check is necessary for the attempt to change the tree, not sufficient. A caller
    running as the sandbox user is refused (`check_caller`)."""
    check_caller()
    parent, top = _open_checkout(path)
    try:
        os.close(parent)
        root = os.fstat(top)
        groups: dict[str, list[str]] = {"private": [], "unwritable": [], "other": []}
        count = 0

        def refuse(group: str, where: str) -> None:
            nonlocal count
            count += 1
            if len(groups[group]) < NAMED_IN_ERROR:
                groups[group].append(where)

        def judge(where: str, st: os.stat_result, is_dir: bool) -> None:
            if not readable_by_sandbox(st.st_uid, st.st_gid, st.st_mode, is_dir=is_dir):
                refuse("private", where)
            elif not writable_by_sandbox(st.st_uid, st.st_gid, st.st_mode, is_dir=is_dir):
                refuse("unwritable", where)

        judge(".", root, True)

        def may_enter(st: os.stat_result) -> bool:
            return readable_by_sandbox(st.st_uid, st.st_gid, st.st_mode, is_dir=True)

        try:
            for entry in _entries(top, may_enter):
                kind = entry.st.st_mode
                if entry.problem == PRIVATE:
                    refuse("private", entry.path)
                elif entry.problem:
                    refuse("other", f"{entry.path} ({entry.problem})")
                elif stat.S_ISDIR(kind) or stat.S_ISREG(kind):
                    judge(entry.path, entry.st, stat.S_ISDIR(kind))
                    if _sticky_blocks(entry):
                        refuse("other", f"{entry.path} (in a sticky directory)")
        except OSError as e:
            raise SandboxWorkDirError(
                f"the work directory cannot be read ({os.strerror(e.errno or 0)})"
            ) from e
        if count:
            raise SandboxWorkDirError(_refusal(count, groups))
    finally:
        os.close(top)


def _mounts_below(path: Path) -> list[str]:
    """Mount points strictly inside `path`, from the kernel's list. A bind mount of a directory
    on the same file system keeps its device number, so only this list shows it. Where there is
    no such list (not Linux) the empty list is returned: there every mount has its own device,
    which the walks see."""
    try:
        with open(MOUNTINFO, "rb") as f:
            data = f.read(MAX_MOUNTINFO_BYTES + 1)
    except FileNotFoundError:
        return []
    except OSError as e:
        raise SandboxWorkDirError(
            f"the list of mounts cannot be read ({os.strerror(e.errno or 0)})"
        ) from e
    if len(data) > MAX_MOUNTINFO_BYTES:
        raise SandboxWorkDirError("the list of mounts is larger than the limit")
    prefix = os.fsencode(os.path.realpath(path)).rstrip(b"/") + b"/"
    found = []
    for line in data.splitlines():
        fields = line.split(b" ")
        if len(fields) < 5:
            continue
        point = re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m.group(1), 8) & 0xFF]), fields[4])
        if point.startswith(prefix):
            found.append(os.fsdecode(point[len(prefix) :]))
    return found


def check_removable_work_dir(path: Path) -> None:
    """Refuse (`SandboxWorkDirError`) a path that is not a work directory, before anything in
    it is removed. Besides the path rules and the caller check, two cheap signs must hold:
    its parent is what `prepare_work_dir` requires (this user's, mode 0700), and the sandbox
    user may write to it by owner and mode bits, as `check_work_dir` requires of every work
    directory an attempt ran in. A home directory or a repository root in the wrong place, or
    one never prepared, fails one of them; such a tree holds nothing uid 10001 made, so the
    caller can remove it without help if that is really meant. A mount point inside it (from
    the kernel's list of mounts, where there is one) is refused too."""
    check_caller()
    parent, top = _open_checkout(path)
    try:
        _require_private_parent(parent, "as for prepare_work_dir; a path elsewhere is not removed")
        root = os.fstat(top)
        if not writable_by_sandbox(root.st_uid, root.st_gid, root.st_mode, is_dir=True):
            raise SandboxWorkDirError(
                f"this is not a work directory: uid {SANDBOX_UID} cannot write to it, so no "
                "attempt ran in it; nothing was removed"
            )
    finally:
        os.close(top)
        os.close(parent)
    if mounts := _mounts_below(path):
        named = ", ".join(repr(m) for m in mounts[:NAMED_IN_ERROR])
        raise SandboxWorkDirError(
            f"a mount point is inside the work directory ({named}); unmount it first, or its "
            "contents would be removed with the work directory; nothing was removed"
        )


REPLACED_BY_LINK = (
    "the work directory is no longer a directory (it was replaced by a link); nothing was "
    "removed through the link"
)


class _StopRemoving(Exception):
    """A bound was reached while removing: the rest is left in place."""


def remove_tree(path: Path) -> list[SkippedPath]:
    """Remove a work directory on the host, by descriptor: never through a link, never into
    another file system (a mount point is reported and left), and within the snapshot's
    bounds (read when called): MAX_ENTRIES entries looked at, MAX_DEPTH levels, and
    SNAPSHOT_TIMEOUT_S of wall clock. Past a bound the rest is left in place and the reason
    is reported against the work directory (path "").

    Returns what was left, bounded like the snapshot's skipped list; an empty list means the
    work directory is gone."""
    problems: list[SkippedPath] = []
    dropped = 0
    deadline = time.monotonic() + limits.SNAPSHOT_TIMEOUT_S
    seen = 0

    def report(where: str, reason: str) -> None:
        nonlocal dropped
        if len(problems) < limits.MAX_SKIPPED:
            problems.append(SkippedPath(where, reason))
        else:
            dropped += 1

    def failed(where: str, e: OSError) -> None:
        report(where, f"cannot remove ({os.strerror(e.errno or 0)})")

    def clear(dfd: int, rel: str, depth: int, device: int) -> bool:
        """Empty one directory; True if nothing is left in it."""
        nonlocal seen
        names = []
        with os.scandir(dfd) as it:
            while (item := next(it, None)) is not None:
                seen += 1
                if seen > limits.MAX_ENTRIES:
                    raise _StopRemoving(
                        f"it holds more than {limits.MAX_ENTRIES} entries; the rest is left"
                    )
                if time.monotonic() >= deadline:
                    raise _StopRemoving("removing it took too much time; the rest is left")
                names.append(item.name)
        empty = True
        for name in names:
            where = f"{rel}/{name}" if rel else name
            try:
                st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            except OSError as e:
                failed(where, e)
                empty = False
                continue
            if not stat.S_ISDIR(st.st_mode):
                try:
                    os.unlink(name, dir_fd=dfd)
                except FileNotFoundError:
                    pass
                except OSError as e:
                    failed(where, e)
                    empty = False
                continue
            if st.st_dev != device:
                report(where, "on another file system (a mount point); not entered or removed")
                empty = False
                continue
            if depth + 1 > limits.MAX_DEPTH:
                report(where, f"nested deeper than {limits.MAX_DEPTH} directories; left")
                empty = False
                continue
            try:
                fd = os.open(name, DIR_FLAGS, dir_fd=dfd)
            except OSError as e:
                failed(where, e)
                empty = False
                continue
            try:
                opened = os.fstat(fd)
                if (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino):
                    report(where, "changed while being removed; left")
                    empty = False
                    continue
                inner = clear(fd, where, depth + 1, device)
            finally:
                os.close(fd)
            if not inner:
                empty = False
                continue
            try:
                os.rmdir(name, dir_fd=dfd)
            except OSError as e:
                failed(where, e)
                empty = False
        return empty

    try:
        parent = os.open(path.parent, PARENT_OPEN_FLAGS)
    except OSError as e:
        return [SkippedPath("", f"its parent cannot be opened ({os.strerror(e.errno or 0)})")]
    try:
        try:
            top = os.open(path.name, DIR_FLAGS, dir_fd=parent)
        except OSError as e:
            if os.path.islink(path):
                return [SkippedPath("", REPLACED_BY_LINK)]
            return [SkippedPath("", f"cannot open ({os.strerror(e.errno or 0)})")]
        try:
            emptied = clear(top, "", 0, _device(top))
        except _StopRemoving as stop:
            report("", str(stop))
            emptied = False
        except OSError as e:
            report("", f"cannot list ({os.strerror(e.errno or 0)})")
            emptied = False
        finally:
            os.close(top)
        if emptied:
            try:
                os.rmdir(path.name, dir_fd=parent)
            except OSError as e:
                failed("", e)
    finally:
        os.close(parent)
    if dropped:
        problems.append(SkippedPath("", f"{dropped} further paths are not listed"))
    return problems


def _refusal(count: int, groups: dict[str, list[str]]) -> str:
    def names(group: str) -> str:
        return ", ".join(repr(x) for x in groups[group])

    named = sum(len(g) for g in groups.values())
    parts = [
        f"the sandbox user (uid {SANDBOX_UID}) could not use {count} entries of the work "
        "directory, judged by owner and mode bits"
        + (f" ({count - named} not named)" if count > named else "")
    ]
    if groups["private"]:
        parts.append(
            f"these look private (the sandbox user cannot read them): {names('private')}; "
            "remove them from the work directory, or open them to others deliberately"
        )
    if groups["unwritable"]:
        parts.append(
            f"these are readable but not writable: {names('unwritable')}; run "
            f"prepare_work_dir on the checkout (its parent must be mode 0700) or give them "
            f"to uid {SANDBOX_UID}"
        )
    if groups["other"]:
        parts.append(f"these cannot be used as they are: {names('other')}")
    return ". ".join(parts)
