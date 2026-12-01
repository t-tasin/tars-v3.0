"""Read a work directory that hostile code has written, without trusting any of it.

The host opens every directory and file itself (descriptor-relative, no link followed, no
blocking open of a pipe), hashes the content and writes git objects into a git directory it
owns. Git never sees the work directory: no in-tree `.gitattributes`, `.gitignore`,
`.gitmodules` or configuration is read by git, and nothing git-shaped inside the work tree is
entered. The result is the id of a git tree object in that host-owned object store.
"""

import hashlib
import os
import secrets
import stat
import zlib
from dataclasses import dataclass
from pathlib import Path

import pathspec

# Limits on what the host reads back. Each one that is exceeded fails the attempt's result.
MAX_FILES = 200_000
MAX_DIRS = 50_000
MAX_DEPTH = 100
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_IGNORE_FILE_BYTES = 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024

DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
GIT_NAMES = {".git", "git~1"}


class SandboxWorkDirError(Exception):
    """The work directory could not be read back safely or exceeded a limit. The attempt's
    result is not trusted."""


@dataclass(frozen=True)
class SkippedPath:
    """A path left out of the snapshot, with the reason. The path is data, not trusted text."""

    path: str
    reason: str


class IgnoreRules:
    """What the repository ignored when the attempt started.

    The rules are the `.gitignore` files of the baseline work tree (read as data, each applying
    relative to its own directory, the deepest matching file deciding, the last matching line
    within a file deciding) and nothing else: no `.git/info/exclude`, no global excludes file,
    no rule written by the attempt. A path that the baseline index tracked is never ignored.
    """

    def __init__(self) -> None:
        self.rules: dict[str, pathspec.GitIgnoreSpec] = {}
        self.tracked: set[str] = set()
        self.tracked_dirs: set[str] = set()

    def learn(self, directory: str, data: bytes) -> None:
        text = data.decode("utf-8", errors="replace")
        self.rules[directory] = pathspec.GitIgnoreSpec.from_lines(text.splitlines())

    def set_tracked(self, paths: set[str]) -> None:
        self.tracked = paths
        self.tracked_dirs = {p.rsplit("/", i)[0] for p in paths for i in range(1, p.count("/") + 1)}

    def ignored(self, path: str, is_dir: bool) -> bool:
        if path in self.tracked or (is_dir and path in self.tracked_dirs):
            return False
        parts = path.split("/")
        for depth in range(len(parts) - 1, -1, -1):
            directory = "/".join(parts[:depth])
            spec = self.rules.get(directory)
            if spec is None:
                continue
            relative = "/".join(parts[depth:]) + ("/" if is_dir else "")
            verdict = spec.check_file(relative).include
            if verdict is not None:
                return verdict
        return False


def write_object(objects: Path, kind: bytes, data: bytes) -> bytes:
    """Store one loose git object (what `git hash-object -w` does) and return its raw id."""
    header = kind + b" " + str(len(data)).encode() + b"\0"
    digest = hashlib.sha1(header + data)  # noqa: S324 - git's object id, not a security hash
    name = digest.hexdigest()
    target = objects / name[:2] / name[2:]
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        temp = objects / f"tmp_{secrets.token_hex(8)}"
        temp.write_bytes(zlib.compress(header + data, 1))
        temp.chmod(0o444)
        temp.replace(target)
    return digest.digest()


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    c = data[pos]
    pos += 1
    value = c & 127
    while c & 128:
        c = data[pos]
        pos += 1
        value = ((value + 1) << 7) | (c & 127)
    return value, pos


def parse_index(data: bytes) -> set[str]:
    """Paths tracked by a git index file (versions 2 to 4). Anything unreadable gives none."""
    try:
        if data[:4] != b"DIRC":
            return set()
        version = int.from_bytes(data[4:8], "big")
        count = int.from_bytes(data[8:12], "big")
        pos, previous, paths = 12, b"", set()
        for _ in range(count):
            start = pos
            mode = int.from_bytes(data[pos + 24 : pos + 28], "big")
            flags = int.from_bytes(data[pos + 60 : pos + 62], "big")
            pos += 62
            if version >= 3 and flags & 0x4000:
                pos += 2
            if version == 4:
                strip, pos = _varint(data, pos)
                end = data.index(b"\0", pos)
                name = previous[: len(previous) - strip] + data[pos:end]
                previous, pos = name, end + 1
            else:
                end = data.index(b"\0", pos)
                name = data[pos:end]
                pos = start + ((pos - start + len(name) + 8) & ~7)
            if mode >> 12 != 0o16:
                paths.add(os.fsdecode(name))
        return paths
    except (ValueError, IndexError):
        return set()


def _read_small(dfd: int, name: str, limit: int) -> bytes | None:
    """A regular file's bytes, or None if it is not a small regular file."""
    try:
        fd = os.open(name, FILE_FLAGS, dir_fd=dfd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            return None
        return os.read(fd, limit + 1)[:limit]
    finally:
        os.close(fd)


def read_tracked_paths(root: Path) -> set[str]:
    """Paths the caller's index tracks, read as data from `.git/index` (never through a link)."""
    try:
        top = os.open(root, DIR_FLAGS)
    except OSError:
        return set()
    try:
        try:
            git = os.open(".git", DIR_FLAGS, dir_fd=top)
        except OSError:
            return set()
        try:
            data = _read_small(git, "index", MAX_INDEX_BYTES)
        finally:
            os.close(git)
    finally:
        os.close(top)
    return parse_index(data) if data else set()


def snapshot(
    root: Path, objects: Path, ignore: IgnoreRules, *, learn: bool
) -> tuple[bytes, list[SkippedPath]]:
    """Write the work directory as a git tree into `objects` and return its raw id.

    With `learn` the `.gitignore` files met on the way become the rules (baseline); without it
    the rules already in `ignore` apply (after the attempt). Regular files are stored by
    content (executable if any execute bit is set), symbolic links by their target text (never
    followed), everything else is skipped: devices, pipes and sockets, directories and files
    the host cannot open, nested repositories (a directory holding an entry named `.git`), the
    top-level `.git`, and paths the baseline ignored.
    """
    skipped: list[SkippedPath] = []
    counts = {"files": 0, "dirs": 0, "bytes": 0}

    def skip(path: str, reason: str) -> None:
        skipped.append(SkippedPath(path, reason))

    def store_file(dfd: int, name: str, path: str, size: int) -> tuple[bytes, int] | None:
        if size > MAX_FILE_BYTES:
            raise SandboxWorkDirError(f"{path}: larger than the per-file limit")
        try:
            fd = os.open(name, FILE_FLAGS, dir_fd=dfd)
        except OSError as e:
            skip(path, f"cannot open ({os.strerror(e.errno or 0)})")
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                skip(path, "changed type while being read")
                return None
            chunks, total = [], 0
            while chunk := os.read(fd, 1 << 20):
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    raise SandboxWorkDirError(f"{path}: larger than the per-file limit")
                chunks.append(chunk)
        except OSError as e:
            skip(path, f"cannot read ({os.strerror(e.errno or 0)})")
            return None
        finally:
            os.close(fd)
        counts["bytes"] += total
        if counts["bytes"] > MAX_TOTAL_BYTES:
            raise SandboxWorkDirError("work directory is larger than the total byte limit")
        mode = 0o100755 if st.st_mode & 0o111 else 0o100644
        return write_object(objects, b"blob", b"".join(chunks)), mode

    def walk(dfd: int, rel: str, depth: int) -> bytes | None:
        if depth > MAX_DEPTH:
            raise SandboxWorkDirError("work directory is nested too deeply")
        counts["dirs"] += 1
        if counts["dirs"] > MAX_DIRS:
            raise SandboxWorkDirError("work directory holds too many directories")
        try:
            with os.scandir(dfd) as it:
                entries = sorted(it, key=lambda e: e.name)
            stats = {e.name: e.stat(follow_symlinks=False) for e in entries}
        except OSError as e:
            skip(rel, f"cannot list ({os.strerror(e.errno or 0)})")
            return None
        if rel and any(e.name.lower() in GIT_NAMES for e in entries):
            skip(rel, "nested repository")
            return None
        if learn and ".gitignore" in stats and stat.S_ISREG(stats[".gitignore"].st_mode):
            data = _read_small(dfd, ".gitignore", MAX_IGNORE_FILE_BYTES)
            if data is None:
                skip(f"{rel}/.gitignore".lstrip("/"), "ignore file unreadable or too large")
            else:
                ignore.learn(rel, data)
        tree: list[tuple[bytes, bytes, bytes]] = []  # (sort key, mode, name+sha)
        for entry in entries:
            name = entry.name
            if name.lower() in GIT_NAMES:
                continue
            path = f"{rel}/{name}" if rel else name
            st = stats[name]
            raw = os.fsencode(name)
            if stat.S_ISDIR(st.st_mode):
                if ignore.ignored(path, True):
                    continue
                try:
                    child = os.open(name, DIR_FLAGS, dir_fd=dfd)
                except OSError as e:
                    skip(path, f"cannot open ({os.strerror(e.errno or 0)})")
                    continue
                try:
                    sub = walk(child, path, depth + 1)
                finally:
                    os.close(child)
                if sub is not None:
                    tree.append((raw + b"/", b"40000", raw + b"\0" + sub))
                continue
            if ignore.ignored(path, False):
                continue
            if stat.S_ISLNK(st.st_mode):
                try:
                    target = os.fsencode(os.readlink(name, dir_fd=dfd))
                except OSError:
                    skip(path, "cannot read link")
                    continue
                kind: tuple[bytes, int] | None = (write_object(objects, b"blob", target), 0o120000)
            elif stat.S_ISREG(st.st_mode):
                kind = store_file(dfd, name, path, st.st_size)
            else:
                skip(path, "special file (" + _kind(st.st_mode) + ")")
                continue
            counts["files"] += 1
            if counts["files"] > MAX_FILES:
                raise SandboxWorkDirError("work directory holds too many files")
            if kind is not None:
                sha, mode = kind
                tree.append((raw, f"{mode:o}".encode(), raw + b"\0" + sha))
        if not tree and rel:
            return None
        body = b"".join(m + b" " + rest for _, m, rest in sorted(tree, key=lambda t: t[0]))
        return write_object(objects, b"tree", body)

    try:
        top = os.open(root, DIR_FLAGS)
    except OSError as e:
        raise SandboxWorkDirError("work directory cannot be opened without following a link") from e
    try:
        if learn:
            ignore.set_tracked(read_tracked_paths(root))
        result = walk(top, "", 0)
    finally:
        os.close(top)
    assert result is not None
    return result, skipped


def _kind(mode: int) -> str:
    for test, label in (
        (stat.S_ISFIFO, "fifo"),
        (stat.S_ISSOCK, "socket"),
        (stat.S_ISCHR, "character device"),
        (stat.S_ISBLK, "block device"),
    ):
        if test(mode):
            return label
    return "unknown"
