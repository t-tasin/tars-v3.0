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
import time
import unicodedata
import zlib
from dataclasses import dataclass
from pathlib import Path

import pathspec

# Limits on what the host reads back. Each one that is exceeded fails the attempt's result.
MAX_ENTRIES = 500_000  # every directory entry of every kind, ignored or not, skipped or not
MAX_FILES = 200_000
MAX_DIRS = 50_000
MAX_DEPTH = 100
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_IGNORE_FILE_BYTES = 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024
# One tracked path from the index: MAX_DEPTH directories and a file, each name at most 255
# bytes, and the slashes between them; every path a snapshot can hold fits.
MAX_INDEX_NAME_BYTES = (MAX_DEPTH + 1) * 256
MAX_INDEX_NAMES_BYTES = 64 * 1024 * 1024  # all tracked paths together, as decoded
MAX_SKIPPED = 1000  # skipped paths kept in the result; the rest are only counted
SNAPSHOT_TIMEOUT_S = 120.0  # wall clock for one whole snapshot

DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
GIT_NAMES = {".git", "git~1"}
# Characters that HFS+ and APFS ignore when comparing names, besides the "format" characters
# (Unicode category Cf) that cover the zero-width ones and the byte order mark.
HFS_IGNORABLE = frozenset(
    "\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u206a\u206b\u206c\u206d\u206e\u206f\ufeff"
)


class _Unlistable(Exception):
    """An entry of a directory cannot be examined: the directory is reported as unlistable."""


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
        self.tracked_dirs: dict[str, dict] = {}

    def learn(self, directory: str, data: bytes) -> None:
        text = data.decode("utf-8", errors="replace")
        self.rules[directory] = pathspec.GitIgnoreSpec.from_lines(text.splitlines())

    def set_tracked(self, paths: set[str]) -> None:
        """Keep the tracked paths and every directory above them.

        The directories are kept as a tree of names, one node per directory, so the cost is
        linear in the total length of the paths however deep they go. More directories than a
        snapshot may hold (MAX_DIRS, read when called) raises `SandboxWorkDirError`."""
        tree: dict[str, dict] = {}
        count = 0
        for path in paths:
            node = tree
            for name in path.split("/")[:-1]:
                child = node.get(name)
                if child is None:
                    count += 1
                    if count > MAX_DIRS:
                        raise SandboxWorkDirError(
                            f"the repository's index tracks files in more than {MAX_DIRS} "
                            "directories, more than a snapshot may hold"
                        )
                    child = node[name] = {}
                node = child
        self.tracked = paths
        self.tracked_dirs = tree

    def is_tracked_dir(self, path: str) -> bool:
        """Whether the baseline index tracked a file somewhere inside this directory."""
        node = self.tracked_dirs
        for name in path.split("/") if path else ():
            node = node.get(name)
            if node is None:
                return False
        return bool(path)

    def ignored(self, path: str, is_dir: bool) -> bool:
        if path in self.tracked or (is_dir and self.is_tracked_dir(path)):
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


def is_git_like(name: str) -> bool:
    """Whether a file system could treat this name as git's own directory.

    One rule for the whole module: the name is folded the way case-insensitive, normalising and
    Windows-style file systems fold it (ignorable and zero-width characters removed, Unicode
    compatibility and case folding, an NTFS stream suffix after `:` dropped, trailing dots and
    spaces dropped) and then compared with `.git` and the short name `git~1`. A name for which
    this is true is never stored, never entered and never put in the patch; it is reported.
    """
    folded = "".join(c for c in name if c not in HFS_IGNORABLE and unicodedata.category(c) != "Cf")
    folded = unicodedata.normalize("NFKC", folded).casefold()
    folded = folded.split(":", 1)[0].rstrip(" .")
    return folded in GIT_NAMES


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


def _varint(data: bytes, pos: int, limit: int) -> tuple[int, int]:
    """git's variable-length number at `pos`, and where it ends. A number that is already over
    `limit` before its last byte is refused there, so a run of continuation bytes costs a few
    reads, not one widening of a huge integer per byte."""
    c = data[pos]
    pos += 1
    value = c & 127
    while c & 128:
        if value > limit:
            raise _BadIndex("an entry's prefix length is out of range")
        c = data[pos]
        pos += 1
        value = ((value + 1) << 7) | (c & 127)
    return value, pos


class _BadIndex(Exception):
    """The index cannot be read as a git index of a known shape."""


def _extensions(data: bytes, pos: int) -> list[bytes]:
    """The signatures of the extensions between the entries and the trailing checksum. They
    must fill that space exactly."""
    end = len(data) - 20
    signatures = []
    while pos < end:
        if pos + 8 > end:
            raise _BadIndex("an extension header is cut short")
        size = int.from_bytes(data[pos + 4 : pos + 8], "big")
        signatures.append(data[pos : pos + 4])
        pos += 8 + size
    if pos != end:
        raise _BadIndex("an extension runs past the end")
    return signatures


def _entries_of(data: bytes, deadline: float) -> tuple[set[str], bool, int]:
    """The tracked paths, whether an entry had an empty name, and where the entries end.

    The work is bounded before it is done: the number of entries (MAX_ENTRIES), the length of
    one name (MAX_INDEX_NAME_BYTES, so no name is scanned for or copied past it), its depth
    (MAX_DEPTH directories), the length of all names together after version 4 has rebuilt
    them from their shared starts (MAX_INDEX_NAMES_BYTES), and the wall clock (`deadline`).
    The limits are read when called."""
    version = int.from_bytes(data[4:8], "big")
    if version not in (2, 3, 4):
        raise _BadIndex(f"version {version} is not one this reader knows")
    count = int.from_bytes(data[8:12], "big")
    if count > MAX_ENTRIES:
        raise _BadIndex(f"it lists more than {MAX_ENTRIES} entries")
    name_cap, total_cap = MAX_INDEX_NAME_BYTES, MAX_INDEX_NAMES_BYTES
    pos, previous, paths, empty, total = 12, b"", set(), False, 0
    for _ in range(count):
        if time.monotonic() >= deadline:
            raise _BadIndex("reading it took too much time")
        start = pos
        if pos + 62 > len(data) - 20:
            raise _BadIndex("an entry is cut short")
        mode = int.from_bytes(data[pos + 24 : pos + 28], "big")
        flags = int.from_bytes(data[pos + 60 : pos + 62], "big")
        pos += 62
        if version >= 3 and flags & 0x4000:
            pos += 2
        kept = 0
        if version == 4:
            strip, pos = _varint(data, pos, name_cap)
            if strip > len(previous):
                raise _BadIndex("an entry strips more of the previous name than it has")
            kept = len(previous) - strip
        end = data.find(b"\0", pos, pos + name_cap - kept + 1)
        if end < 0:
            raise _BadIndex(f"an entry's name is longer than {name_cap} bytes")
        total += kept + end - pos
        if total > total_cap:
            raise _BadIndex(f"its names add up to more than {total_cap} bytes")
        name = previous[:kept] + data[pos:end]
        if version == 4:
            previous, pos = name, end + 1
        else:
            pos = start + ((pos - start + len(name) + 8) & ~7)
        if name.count(b"/") > MAX_DEPTH:
            raise _BadIndex(f"an entry's name is nested deeper than {MAX_DEPTH} directories")
        if flags & 0xFFF != min(len(name), 0xFFF):
            # git records the name's length in the flags; a mismatch means the entries are
            # laid out differently (another object hash) or the file is damaged
            raise _BadIndex("an entry's recorded name length does not match its name")
        if pos > len(data) - 20:
            raise _BadIndex("an entry runs into the checksum")
        empty = empty or not name
        if mode >> 12 != 0o16:
            paths.add(os.fsdecode(name))
    return paths, empty, pos


def parse_index(data: bytes, *, deadline: float | None = None) -> set[str]:
    """Paths tracked by a git index file: versions 2 to 4, SHA-1 object ids.

    Anything else raises `SandboxWorkDirError`, because reading no tracked paths from an index
    that exists would let a tracked file the baseline ignore rules match drop out of the patch
    without a word: a file that is not an index, an unknown version, an entry or extension cut
    short, a recorded name length that does not match (another object hash, such as a SHA-256
    repository, lays entries out differently), and a trailing checksum that is neither the
    SHA-1 of the content nor all zeros (`index.skipHash`).

    A split index raises too: it keeps most entries in a shared index file and lists only
    replacements here, some with empty names, so reading this file alone would lose tracked
    paths. It is found by its `link` extension or by an empty entry name, and is refused
    rather than resolved, so no second file is parsed.

    The work is bounded (see `_entries_of`); `deadline` is a `time.monotonic()` value and
    defaults to SNAPSHOT_TIMEOUT_S from now. Each breach raises `SandboxWorkDirError` too, so a
    real repository with paths longer or deeper than a snapshot can hold is refused."""
    if deadline is None:
        deadline = time.monotonic() + SNAPSHOT_TIMEOUT_S
    try:
        if len(data) < 32 or data[:4] != b"DIRC":
            raise _BadIndex("it does not start like a git index")
        trailer = data[-20:]
        digest = hashlib.sha1(memoryview(data)[:-20]).digest()  # noqa: S324 - git's index checksum
        if trailer != digest and trailer != b"\0" * 20:
            raise _BadIndex("its checksum does not match (damaged, or not a SHA-1 repository)")
        paths, empty, pos = _entries_of(data, deadline)
        signatures = _extensions(data, pos)
    except (ValueError, IndexError, _BadIndex) as e:
        reason = str(e) if isinstance(e, _BadIndex) else "it is cut short or damaged"
        raise SandboxWorkDirError(
            f"the repository's index cannot be read ({reason}); the attempt is refused rather "
            "than guess which paths are tracked"
        ) from e
    if empty or b"link" in signatures:
        raise SandboxWorkDirError(
            "the repository uses a split index, which is not supported; run "
            "`git update-index --no-split-index` in the checkout first"
        )
    return paths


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


def _read_index(git: int) -> bytes | None:
    """The bytes of `.git/index`, or None when there is no index file. An index that exists
    but is not a regular file, cannot be opened, or is over MAX_INDEX_BYTES raises."""
    try:
        fd = os.open("index", FILE_FLAGS, dir_fd=git)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise SandboxWorkDirError(
            f"the repository's index cannot be opened ({os.strerror(e.errno or 0)})"
        ) from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SandboxWorkDirError("the repository's index is not a regular file")
        chunks, total = [], 0
        while chunk := os.read(fd, 1 << 20):
            total += len(chunk)
            if total > MAX_INDEX_BYTES:
                raise SandboxWorkDirError("the repository's index is larger than the limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


USE_A_FULL_CLONE = "use a full clone (with its own `.git` directory) as the work directory"


def _open_git_dir(top: int) -> int | None:
    """The caller's `.git` directory opened, or None when there is no `.git` at all. Anything
    else that stands there is refused: only "the name does not exist" means "no repository"."""
    try:
        return os.open(".git", DIR_FLAGS, dir_fd=top)
    except FileNotFoundError:
        return None
    except OSError as e:
        try:
            st = os.stat(".git", dir_fd=top, follow_symlinks=False)
        except OSError:
            st = None
        if st is not None and stat.S_ISREG(st.st_mode):
            found = (
                "`.git` is a file (a linked worktree or a submodule checkout), and the git "
                "directory it names is not read"
            )
        elif st is not None and stat.S_ISLNK(st.st_mode):
            found = "`.git` is a symbolic link, which is not followed"
        else:
            found = f"`.git` cannot be opened ({os.strerror(e.errno or 0)})"
        raise SandboxWorkDirError(
            f"the tracked paths cannot be read: {found}; {USE_A_FULL_CLONE}"
        ) from e


def read_tracked_paths(root: Path, *, deadline: float | None = None) -> set[str]:
    """Paths the caller's index tracks, read as data from `.git/index` (never through a link).

    No `.git` at all, or no index file in the `.git` directory (a repository with nothing
    added yet), means nothing is tracked. Anything else at `.git` raises
    `SandboxWorkDirError`: a file (a linked worktree or a submodule names its git directory
    elsewhere, which is not followed), a link, or a directory that cannot be opened. So does
    an index that exists but cannot be read (see `parse_index`)."""
    try:
        top = os.open(root, DIR_FLAGS)
    except OSError as e:
        raise SandboxWorkDirError("work directory cannot be opened without following a link") from e
    try:
        git = _open_git_dir(top)
        if git is None:
            return set()
        try:
            data = _read_index(git)
        finally:
            os.close(git)
    finally:
        os.close(top)
    return set() if data is None else parse_index(data, deadline=deadline)


def snapshot(
    root: Path,
    objects: Path,
    ignore: IgnoreRules,
    *,
    learn: bool,
    max_entries: int | None = None,
    max_skipped: int | None = None,
    deadline_s: float | None = None,
) -> tuple[bytes, list[SkippedPath]]:
    """Write the work directory as a git tree into `objects` and return its raw id.

    With `learn` the `.gitignore` files met on the way become the rules (baseline); without it
    the rules already in `ignore` apply (after the attempt). Regular files are stored by
    content (executable if any execute bit is set), symbolic links by their target text (never
    followed), everything else is skipped: devices, pipes and sockets, directories and files
    the host cannot open, paths the baseline ignored, and every entry whose name `is_git_like`.

    A directory that holds a git-like entry is a nested repository and is left out whole, unless
    the baseline index tracked files inside it: then only the git-like entry itself is left out
    and its tracked siblings stay, so a planted marker cannot make tracked files look deleted.

    Bounds. Every entry of every directory (any kind, ignored or not) counts against one cap,
    `max_entries`, checked while the directory is listed; the listing is read lazily and never
    held in full. `max_skipped` bounds the skipped list (the first ones are kept and the rest
    are counted in a last item). `deadline_s` bounds the wall clock of the whole call, checked
    inside the walk. A cap or the deadline raises `SandboxWorkDirError`; there is no partial
    result. The three default to the module constants, read when called.
    """
    entry_cap = MAX_ENTRIES if max_entries is None else max_entries
    skip_cap = MAX_SKIPPED if max_skipped is None else max_skipped
    deadline = time.monotonic() + (SNAPSHOT_TIMEOUT_S if deadline_s is None else deadline_s)
    skipped: list[SkippedPath] = []
    counts = {"files": 0, "dirs": 0, "bytes": 0, "entries": 0, "skips": 0}

    def skip(path: str, reason: str) -> None:
        counts["skips"] += 1
        if len(skipped) < skip_cap:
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

    def learn_ignore_file(dfd: int, rel: str) -> None:
        try:
            st = os.stat(".gitignore", dir_fd=dfd, follow_symlinks=False)
        except OSError:
            return
        if not stat.S_ISREG(st.st_mode):
            return
        data = _read_small(dfd, ".gitignore", MAX_IGNORE_FILE_BYTES)
        if data is None:
            skip(f"{rel}/.gitignore".lstrip("/"), "ignore file unreadable or too large")
        else:
            ignore.learn(rel, data)

    def walk(dfd: int, rel: str, depth: int) -> bytes | None:
        if depth > MAX_DEPTH:
            raise SandboxWorkDirError("work directory is nested too deeply")
        counts["dirs"] += 1
        if counts["dirs"] > MAX_DIRS:
            raise SandboxWorkDirError("work directory holds too many directories")
        if learn:
            learn_ignore_file(dfd, rel)
        tracked_here = ignore.is_tracked_dir(rel)
        skipped_before = (len(skipped), counts["skips"])
        tree: list[tuple[bytes, bytes, bytes]] = []  # (sort key, mode, name+sha)
        try:
            with os.scandir(dfd) as it:
                while (entry := next(it, None)) is not None:
                    counts["entries"] += 1
                    if counts["entries"] > entry_cap:
                        raise SandboxWorkDirError("work directory holds too many entries")
                    if time.monotonic() >= deadline:
                        raise SandboxWorkDirError("reading the work directory took too much time")
                    name = entry.name
                    path = f"{rel}/{name}" if rel else name
                    if is_git_like(name):
                        if rel and not tracked_here:
                            # a nested repository: leave the whole directory out
                            del skipped[skipped_before[0] :]
                            counts["skips"] = skipped_before[1]
                            skip(rel, "nested repository")
                            return None
                        if rel or name != ".git":  # the top-level `.git` is the caller's own
                            skip(path, "name that git treats as its own directory")
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError as e:
                        raise _Unlistable(e) from e
                    item = read_entry(dfd, st, name, path, depth)
                    if item is not None:
                        tree.append(item)
        except (OSError, _Unlistable) as e:
            cause = e.args[0] if isinstance(e, _Unlistable) else e
            skip(rel, f"cannot list ({os.strerror(cause.errno or 0)})")
            return None
        if not tree and rel:
            return None
        body = b"".join(m + b" " + rest for _, m, rest in sorted(tree, key=lambda t: t[0]))
        return write_object(objects, b"tree", body)

    def read_entry(
        dfd: int, st: os.stat_result, name: str, path: str, depth: int
    ) -> tuple[bytes, bytes, bytes] | None:
        raw = os.fsencode(name)
        if stat.S_ISDIR(st.st_mode):
            if ignore.ignored(path, True):
                return None
            try:
                child = os.open(name, DIR_FLAGS, dir_fd=dfd)
            except OSError as e:
                skip(path, f"cannot open ({os.strerror(e.errno or 0)})")
                return None
            try:
                sub = walk(child, path, depth + 1)
            finally:
                os.close(child)
            return None if sub is None else (raw + b"/", b"40000", raw + b"\0" + sub)
        if ignore.ignored(path, False):
            return None
        if stat.S_ISLNK(st.st_mode):
            try:
                target = os.fsencode(os.readlink(name, dir_fd=dfd))
            except OSError:
                skip(path, "cannot read link")
                return None
            kind: tuple[bytes, int] | None = (write_object(objects, b"blob", target), 0o120000)
        elif stat.S_ISREG(st.st_mode):
            kind = store_file(dfd, name, path, st.st_size)
        else:
            skip(path, "special file (" + _kind(st.st_mode) + ")")
            return None
        counts["files"] += 1
        if counts["files"] > MAX_FILES:
            raise SandboxWorkDirError("work directory holds too many files")
        if kind is None:
            return None
        sha, mode = kind
        return raw, f"{mode:o}".encode(), raw + b"\0" + sha

    try:
        top = os.open(root, DIR_FLAGS)
    except OSError as e:
        raise SandboxWorkDirError("work directory cannot be opened without following a link") from e
    try:
        if learn:
            ignore.set_tracked(read_tracked_paths(root, deadline=deadline))
        result = walk(top, "", 0)
    finally:
        os.close(top)
    assert result is not None
    if counts["skips"] > len(skipped):
        more = counts["skips"] - len(skipped)
        skipped.append(SkippedPath("", f"{more} further paths were skipped and are not listed"))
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
