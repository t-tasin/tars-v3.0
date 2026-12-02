"""What the host reads back from a work directory after an attempt, and what it leaves out."""

import asyncio
import hashlib
import os
import subprocess
import time
import tracemalloc
from pathlib import Path

import pytest

from tars.sandbox import runner, snapshot
from tars.sandbox.runner import (
    SandboxEnvironmentError,
    SandboxResult,
    SandboxWorkDirError,
    run_attempt,
)
from tars.sandbox.snapshot import IgnoreRules, parse_index
from tars.sandbox.workdir import prepare_work_dir
from tests.sandbox.conftest import FakeDocker

TOKEN = "tars_rt_0123456789abcdef"
BOUND_S = 30


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, env=env, capture_output=True, text=True
    ).stdout


async def _run(fake: FakeDocker, repo: Path, script: str) -> SandboxResult:
    fake.sandbox_runs(script)
    return await asyncio.wait_for(
        run_attempt(fake.settings, run_token=TOKEN, repo_dir=repo, command=["true"]), BOUND_S
    )


def _files(result: SandboxResult) -> set[str]:
    return {
        line.split(" b/", 1)[1]
        for line in result.patch.splitlines()
        if line.startswith("diff --git ")
    }


def _skipped(result: SandboxResult) -> dict[str, str]:
    return {s.path: s.reason for s in result.skipped}


@pytest.mark.parametrize(
    "script",
    [
        "mkfifo .gitattributes",
        "mkdir sub; mkfifo sub/.gitattributes; echo x > sub/f",
        "mkfifo .gitignore",
        "mkfifo .gitmodules; mkfifo .mailmap",
        "python3 -c \"import socket; s=socket.socket(socket.AF_UNIX); s.bind('sock')\"",
    ],
    ids=["attributes", "nested-attributes", "gitignore", "gitmodules", "socket"],
)
async def test_pipes_and_sockets_never_hang_or_reach_git(
    tmp_repo: Path, fake_docker: FakeDocker, script: str
):  # CORE-19
    result = await _run(fake_docker, tmp_repo, script + "\necho changed >> README.txt\n")
    assert "+changed" in result.patch
    assert any("special file" in s.reason for s in result.skipped)


async def test_a_device_node_is_skipped_when_one_can_be_made(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    probe = subprocess.run(  # noqa: ASYNC221
        ["mknod", str(tmp_repo / "dev0"), "c", "1", "3"], capture_output=True
    )
    if probe.returncode != 0:
        pytest.skip("this user cannot create a device node")
    result = await _run(fake_docker, tmp_repo, "echo changed >> README.txt\n")
    assert "special file (character device)" in _skipped(result)["dev0"]


async def test_unreadable_entries_are_skipped_and_reported_not_fatal(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    script = (
        "mkdir locked && echo hidden > locked/f && chmod 444 locked\n"
        "mkdir closed && echo hidden > closed/f && chmod 000 closed\n"
        "echo secret > zero && chmod 000 zero\n"
        "echo visible > ok.txt\n"
    )
    try:
        result = await _run(fake_docker, tmp_repo, script + "echo changed >> README.txt\n")
    finally:
        for name in ("locked", "closed"):
            (tmp_repo / name).chmod(0o755)
    skipped = _skipped(result)
    assert {"locked", "closed", "zero"} <= set(skipped)
    assert all("cannot" in skipped[k] for k in ("locked", "closed", "zero"))
    assert "+changed" in result.patch and "b/ok.txt" in result.patch
    assert "hidden" not in result.patch and "secret" not in result.patch


def _repo_with_ignore(repo: Path, rules: str, tracked_ignored: dict[str, str] | None = None):
    (repo / ".gitignore").write_text(rules)
    for name, text in (tracked_ignored or {}).items():
        (repo / name).write_text(text)
    _git(repo, "add", "-f", "-A")
    _git(repo, "commit", "-qm", "ignore rules")
    prepare_work_dir(repo)


async def test_files_ignored_by_the_baseline_stay_out_of_the_patch(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    _repo_with_ignore(tmp_repo, "node_modules/\n*.log\n")
    (tmp_repo / "node_modules").mkdir()
    (tmp_repo / "node_modules" / "old.js").write_text("old")
    prepare_work_dir(tmp_repo)
    result = await _run(
        fake_docker,
        tmp_repo,
        "mkdir -p node_modules/pkg && echo x > node_modules/pkg/index.js\n"
        "echo noise > build.log; echo code > src.py\n",
    )
    assert _files(result) == {"src.py"}


async def test_a_tracked_file_that_matches_a_rule_still_appears_when_changed(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    _repo_with_ignore(tmp_repo, "*.log\n", {"tracked.log": "one\n"})
    result = await _run(
        fake_docker,
        tmp_repo,
        "echo two >> tracked.log; echo new > fresh.log; echo c >> README.txt\n",
    )
    assert _files(result) == {"tracked.log", "README.txt"}


async def test_rules_written_by_the_attempt_are_not_consulted(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    _repo_with_ignore(tmp_repo, "*.log\n")
    result = await _run(
        fake_docker,
        tmp_repo,
        "printf '*\\n!.gitignore\\n' > .gitignore; echo code > src.py; echo l > hidden.log\n",
    )
    assert _files(result) == {"src.py", ".gitignore"}


async def test_nested_ignore_files_apply_to_their_own_directory(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    _repo_with_ignore(tmp_repo, "/top.txt\n")
    (tmp_repo / "sub").mkdir()
    (tmp_repo / "sub" / ".gitignore").write_text("*.tmp\n!keep.tmp\n")
    _git(tmp_repo, "add", "-A")
    _git(tmp_repo, "commit", "-qm", "sub rules")
    prepare_work_dir(tmp_repo)
    result = await _run(
        fake_docker,
        tmp_repo,
        "echo 1 > top.txt; echo 2 > sub/top.txt; echo 3 > sub/a.tmp; echo 4 > sub/keep.tmp\n"
        "echo 5 > a.tmp\n",
    )
    assert _files(result) == {"sub/top.txt", "sub/keep.tmp", "a.tmp"}


def test_the_deepest_matching_ignore_file_decides():
    rules = IgnoreRules()
    rules.learn("", b"*.dat\n")
    rules.learn("sub", b"!keep.dat\nbuild/\n")
    assert rules.ignored("x.dat", False)
    assert rules.ignored("sub/x.dat", False)
    assert not rules.ignored("sub/keep.dat", False)
    assert rules.ignored("sub/build", True)
    assert rules.ignored("sub/build/out.o", False)
    assert not rules.ignored("build", True)


def test_tracked_paths_are_never_ignored():
    rules = IgnoreRules()
    rules.learn("", b"vendor/\n")
    rules.set_tracked({"vendor/lib/a.py"})
    assert not rules.ignored("vendor", True)
    assert not rules.ignored("vendor/lib", True)
    assert not rules.ignored("vendor/lib/a.py", False)
    assert rules.ignored("vendor/other", True)


@pytest.mark.parametrize("version", [2, 3, 4])
def test_the_index_reader_matches_git(tmp_repo: Path, version: int):
    (tmp_repo / "dir").mkdir()
    (tmp_repo / "dir" / "a.txt").write_text("a")
    (tmp_repo / "dir" / "b.txt").write_text("b")
    (tmp_repo / "x y.txt").write_text("odd name")
    _git(tmp_repo, "add", "-A")
    if version == 3:
        (tmp_repo / "intent.txt").write_text("i")
        _git(tmp_repo, "add", "-N", "intent.txt")
    _git(tmp_repo, "update-index", "--index-version", "4" if version == 4 else "2")
    expected = set(_git(tmp_repo, "ls-files").splitlines())
    assert parse_index((tmp_repo / ".git" / "index").read_bytes()) == expected
    assert len(expected) >= 4


def _split_index_repo(repo: Path) -> None:
    """A tracked file that the baseline `.gitignore` matches, then a split index in which the
    main index holds only replacement entries and points at a shared index file."""
    _repo_with_ignore(repo, "*.log\n", {"tracked.log": "one\n", "other.txt": "o\n"})
    _git(repo, "update-index", "--split-index")
    (repo / "other.txt").write_text("o2\n")
    _git(repo, "add", "other.txt")
    assert any(p.name.startswith("sharedindex.") for p in (repo / ".git").iterdir())
    prepare_work_dir(repo)


def test_a_split_index_is_refused_not_misread(tmp_repo: Path):  # CORE-19
    _split_index_repo(tmp_repo)
    with pytest.raises(SandboxWorkDirError, match="split index"):
        parse_index((tmp_repo / ".git" / "index").read_bytes())


async def test_an_attempt_over_a_split_index_is_refused_before_it_starts(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    """Read naively, a split index lists replacement entries with empty names instead of the
    tracked paths, so a tracked file that the baseline rules ignore would vanish from the
    patch. The runner refuses instead of guessing."""
    _split_index_repo(tmp_repo)
    with pytest.raises(SandboxWorkDirError, match="split index"):
        await _run(fake_docker, tmp_repo, "echo two >> tracked.log\n")
    assert not any(c[0] == "run" for c in fake_docker.calls())


def _signed(body: bytes) -> bytes:
    return body + hashlib.sha1(body).digest()  # noqa: S324 - git's index checksum


def _one_entry_index(name: bytes) -> bytes:
    """A version 2 index with one regular-file entry, signed like git signs it."""
    entry = b"\0" * 24 + (0o100644).to_bytes(4, "big") + b"\0" * 12 + b"\1" * 20
    entry += len(name).to_bytes(2, "big") + name
    entry += b"\0" * (8 - (len(entry) % 8))
    return _signed(b"DIRC" + (2).to_bytes(4, "big") + (1).to_bytes(4, "big") + entry)


def test_the_hand_built_index_is_read_like_one_git_wrote():
    assert parse_index(_one_entry_index(b"a.txt")) == {"a.txt"}


@pytest.mark.parametrize(
    "data",
    [
        b"not an index",
        b"DIRC" + b"\0\0\0\2" + b"\0\0\0\5" + b"short",
        _signed(b"DIRC" + (5).to_bytes(4, "big") + (0).to_bytes(4, "big")),  # unknown version
        _one_entry_index(b"a.txt")[:-25],  # truncated
        _one_entry_index(b"a.txt")[:-20] + b"\x01" * 20,  # checksum does not match
        _signed(_one_entry_index(b"a.txt")[:-20] + b"XTRA\0\0\0\x09abc"),  # extension cut short
    ],
    ids=["not-an-index", "short", "version-5", "truncated", "bad-checksum", "bad-extension"],
)
def test_an_index_that_cannot_be_read_is_refused(data: bytes):  # CORE-19
    """Reading no tracked paths from it would drop ignored-but-tracked edits from the patch,
    which is exactly the harm a split index caused; the attempt is refused instead."""
    with pytest.raises(SandboxWorkDirError, match="index"):
        parse_index(data)


def test_a_damaged_index_on_disk_is_refused(tmp_repo: Path):
    index = tmp_repo / ".git" / "index"
    data = index.read_bytes()
    index.write_bytes(data[: len(data) // 2])
    with pytest.raises(SandboxWorkDirError, match="index"):
        snapshot.read_tracked_paths(tmp_repo)


def test_an_index_over_the_size_cap_is_refused(tmp_repo: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(snapshot, "MAX_INDEX_BYTES", 16)
    with pytest.raises(SandboxWorkDirError, match="index"):
        snapshot.read_tracked_paths(tmp_repo)


def test_an_index_that_is_not_a_regular_file_is_refused(tmp_repo: Path):
    index = tmp_repo / ".git" / "index"
    index.unlink()
    index.mkdir()
    with pytest.raises(SandboxWorkDirError, match="index"):
        snapshot.read_tracked_paths(tmp_repo)


def test_the_index_of_a_sha256_repository_is_refused(tmp_path: Path):
    repo = tmp_path / "sha256"
    repo.mkdir()
    _git(repo, "init", "-q", "--object-format=sha256")
    (repo / "a.txt").write_text("a")
    _git(repo, "add", "a.txt")
    with pytest.raises(SandboxWorkDirError, match="index"):
        snapshot.read_tracked_paths(repo)


def test_the_index_of_a_sha256_repository_without_a_checksum_is_refused(tmp_path: Path):
    """With `index.skipHash` the trailer is zeros, so only the entry layout can tell."""
    repo = tmp_path / "sha256"
    repo.mkdir()
    _git(repo, "init", "-q", "--object-format=sha256")
    for name in ("a.txt", "bb.txt", "ccc.txt"):
        (repo / name).write_text(name)
    _git(repo, "-c", "index.skipHash=true", "add", ".")
    with pytest.raises(SandboxWorkDirError, match="index"):
        snapshot.read_tracked_paths(repo)


def test_an_entry_whose_recorded_name_length_differs_is_refused():
    good = _one_entry_index(b"a.txt")[:-20]
    flags_at = 12 + 60
    bad = good[:flags_at] + (4).to_bytes(2, "big") + good[flags_at + 2 :]
    with pytest.raises(SandboxWorkDirError, match="name length"):
        parse_index(_signed(bad))


def test_no_git_directory_or_no_index_means_nothing_is_tracked(tmp_path: Path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert snapshot.read_tracked_paths(plain) == set()
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    _git(fresh, "init", "-q")
    assert not (fresh / ".git" / "index").exists()
    assert snapshot.read_tracked_paths(fresh) == set()


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a file whatever its mode")
def test_an_index_that_cannot_be_opened_is_refused(tmp_repo: Path):
    index = tmp_repo / ".git" / "index"
    index.chmod(0)
    try:
        with pytest.raises(SandboxWorkDirError, match="index cannot be opened"):
            snapshot.read_tracked_paths(tmp_repo)
    finally:
        index.chmod(0o644)


def test_a_linked_worktree_is_refused_not_read_as_nothing_tracked(tmp_repo: Path):
    """Its `.git` is a file naming a git directory elsewhere. Read as "nothing tracked", a
    tracked file that the baseline rules ignore would drop out of the patch."""
    worktree = tmp_repo.parent / "linked"
    _git(tmp_repo, "worktree", "add", "-q", str(worktree))
    assert (worktree / ".git").is_file()
    with pytest.raises(SandboxWorkDirError, match=r"`\.git` is a file.*full clone"):
        snapshot.read_tracked_paths(worktree)


def test_a_git_entry_that_is_a_link_is_refused(tmp_repo: Path, tmp_path: Path):
    (tmp_repo / ".git").rename(tmp_path / "elsewhere.git")
    (tmp_repo / ".git").symlink_to(tmp_path / "elsewhere.git")
    with pytest.raises(SandboxWorkDirError, match=r"`\.git` is a symbolic link.*full clone"):
        snapshot.read_tracked_paths(tmp_repo)


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a directory whatever its mode")
def test_a_git_directory_that_cannot_be_opened_is_refused(tmp_repo: Path):
    (tmp_repo / ".git").chmod(0)
    try:
        with pytest.raises(SandboxWorkDirError, match=r"`\.git` cannot be opened.*full clone"):
            snapshot.read_tracked_paths(tmp_repo)
    finally:
        (tmp_repo / ".git").chmod(0o755)


async def test_an_attempt_over_a_linked_worktree_is_refused_before_it_starts(
    tmp_repo: Path, fake_docker: FakeDocker
):
    worktree = tmp_repo.parent / "linked"
    _git(tmp_repo, "worktree", "add", "-q", str(worktree))
    assert prepare_work_dir(worktree) == []
    with pytest.raises(SandboxWorkDirError, match="full clone"):
        await _run(fake_docker, worktree, "echo two >> README.txt\n")
    assert not any(c[0] == "run" for c in fake_docker.calls())


def test_an_index_written_without_a_checksum_is_read(tmp_repo: Path):
    (tmp_repo / "b.txt").write_text("b")
    _git(tmp_repo, "-c", "index.skipHash=true", "add", "b.txt")
    assert (tmp_repo / ".git" / "index").read_bytes()[-20:] == b"\0" * 20
    expected = set(_git(tmp_repo, "ls-files").splitlines())
    assert parse_index((tmp_repo / ".git" / "index").read_bytes()) == expected


def test_a_split_index_is_found_by_its_link_extension_alone():
    """Built by hand: real split indexes also hold an entry with an empty name, which would
    hide whether the extension alone is noticed."""
    plain = _one_entry_index(b"a.txt")[:-20]
    data = _signed(plain + b"link" + (20).to_bytes(4, "big") + b"\0" * 20)
    with pytest.raises(SandboxWorkDirError, match="split index"):
        parse_index(data)


def test_a_split_index_is_found_by_an_empty_entry_name_alone():
    data = _one_entry_index(b"")
    assert b"link" not in data
    with pytest.raises(SandboxWorkDirError, match="split index"):
        parse_index(data)


def _entry_header(name_length: int) -> bytes:
    """The fixed part of an index entry for a regular file; git saturates the length at 0xFFF."""
    return (
        b"\0" * 24
        + (0o100644).to_bytes(4, "big")
        + b"\0" * 12
        + b"\1" * 20
        + min(name_length, 0xFFF).to_bytes(2, "big")
    )


def _v2_index(names: list[bytes]) -> bytes:
    body = b"DIRC" + (2).to_bytes(4, "big") + len(names).to_bytes(4, "big")
    for name in names:
        entry = _entry_header(len(name)) + name
        body += entry + b"\0" * (8 - (len(entry) % 8))
    return _signed(body)


def _v4_growing_index(count: int) -> bytes:
    """A version 4 index whose entry i keeps the whole previous name and adds one byte, so
    the file grows by 65 bytes an entry while the names it describes grow by i bytes."""
    body = b"DIRC" + (4).to_bytes(4, "big") + count.to_bytes(4, "big")
    for i in range(1, count + 1):
        body += _entry_header(i) + b"\0" + b"a" + b"\0"
    return _signed(body)


def _peak_bytes(call) -> int:
    """The most memory Python allocated while `call` ran, whether it returned or raised."""
    tracemalloc.start()
    try:
        call()
    except SandboxWorkDirError:
        pass
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return peak


def test_a_name_up_to_the_limit_is_read_and_a_longer_one_refused():
    """The limit fits every path a snapshot can hold: MAX_DEPTH directories and a file, each
    name at most 255 bytes, with the slashes between them. git itself writes paths longer than
    4096 bytes when asked to, so the limit is not PATH_MAX."""
    limit = snapshot.MAX_INDEX_NAME_BYTES
    component = b"d" * 255
    deepest = b"/".join([component] * (snapshot.MAX_DEPTH + 1))
    assert len(deepest) <= limit
    assert parse_index(_v2_index([deepest])) == {os.fsdecode(deepest)}
    long_path = b"/".join([b"d" * 200] * 25) + b"/f.txt"  # about 5000 bytes
    assert parse_index(_v2_index([long_path])) == {os.fsdecode(long_path)}
    with pytest.raises(SandboxWorkDirError, match=f"longer than {limit} bytes"):
        parse_index(_v2_index([b"x" * (limit + 1)]))


def test_a_huge_name_is_refused_without_being_copied():
    data = _v2_index([b"x" * (1 << 20)])
    assert _peak_bytes(lambda: parse_index(data)) < 64 * 1024
    with pytest.raises(SandboxWorkDirError, match="longer than"):
        parse_index(data)


def test_a_name_nested_deeper_than_the_snapshot_can_go_is_refused():
    depth = snapshot.MAX_DEPTH
    assert parse_index(_v2_index([b"a/" * depth + b"f"])) == {"a/" * depth + "f"}
    with pytest.raises(SandboxWorkDirError, match=f"deeper than {depth} directories"):
        parse_index(_v2_index([b"a/" * (depth + 1) + b"f"]))


def test_a_deep_slash_only_name_costs_no_more_than_its_own_size():
    """A name like `a/a/a/.../f` of 60 KB once made its parent directories cost hundreds of
    megabytes: it is now refused before anything is built from it."""
    data = _v2_index([b"a/" * 30_000 + b"f"])
    assert _peak_bytes(lambda: IgnoreRules().set_tracked(parse_index(data))) < 64 * 1024


def test_the_parent_directories_of_tracked_paths_cost_linear_memory():
    path = "/".join(["d" * 250] * snapshot.MAX_DEPTH) + "/f"
    rules = IgnoreRules()
    assert _peak_bytes(lambda: rules.set_tracked({path})) < 4 * len(path) + 64 * 1024
    assert not rules.ignored(path.rsplit("/", 1)[0], True)
    assert not rules.ignored("d" * 250, True)


def test_more_tracked_directories_than_a_snapshot_can_hold_are_refused(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(snapshot, "MAX_DIRS", 3)
    IgnoreRules().set_tracked({"a/x", "b/x", "c/x"})
    with pytest.raises(SandboxWorkDirError, match="more than 3 directories"):
        IgnoreRules().set_tracked({"a/x", "b/x", "c/x", "d/x"})


def test_an_index_with_more_entries_than_the_entry_cap_is_refused(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(snapshot, "MAX_ENTRIES", 2)
    assert parse_index(_v2_index([b"a", b"b"])) == {"a", "b"}
    with pytest.raises(SandboxWorkDirError, match="more than 2 entries"):
        parse_index(_v2_index([b"a", b"b", b"c"]))


def test_names_that_add_up_past_the_cap_are_refused_while_memory_stays_bounded(
    monkeypatch: pytest.MonkeyPatch,
):
    """Version 4 shares each name's start with the previous one, so a small file can describe
    names far larger than itself: 2000 entries (130 KB) describe 2 MB of names."""
    monkeypatch.setattr(snapshot, "MAX_INDEX_NAMES_BYTES", 64 * 1024)
    data = _v4_growing_index(2000)
    with pytest.raises(SandboxWorkDirError, match=f"add up to more than {64 * 1024} bytes"):
        parse_index(data)
    assert _peak_bytes(lambda: parse_index(data)) < 4 * 64 * 1024
    assert len(parse_index(_v4_growing_index(300))) == 300  # 45 KB of names: under the cap


class _CountedBytes(bytes):
    """Bytes that count how many single bytes are read from them by index."""

    reads = 0

    def __getitem__(self, key):
        if isinstance(key, int):
            type(self).reads += 1
        return super().__getitem__(key)


def test_an_endless_prefix_length_is_refused_after_a_few_bytes():
    """The prefix length of a version 4 entry is a variable-length number; read naively, each
    continuation byte widens it, and 0.4 MB of them took half a minute."""
    body = b"DIRC" + (4).to_bytes(4, "big") + (1).to_bytes(4, "big")
    body += _entry_header(1) + b"\x80" * 100_000 + b"\0" + b"a\0"
    data = _CountedBytes(_signed(body))
    _CountedBytes.reads = 0
    with pytest.raises(SandboxWorkDirError, match="prefix length"):
        parse_index(data)
    assert _CountedBytes.reads < 64


def test_reading_the_index_stops_at_the_deadline(tmp_repo: Path):
    data = (tmp_repo / ".git" / "index").read_bytes()
    assert parse_index(data, deadline=time.monotonic() + 60)
    with pytest.raises(SandboxWorkDirError, match="index.*took too much time"):
        parse_index(data, deadline=time.monotonic() - 1)
    with pytest.raises(SandboxWorkDirError, match="index.*took too much time"):
        snapshot.read_tracked_paths(tmp_repo, deadline=time.monotonic() - 1)


async def test_an_attempt_over_a_damaged_index_is_refused_before_it_starts(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    index = tmp_repo / ".git" / "index"
    index.write_bytes(index.read_bytes()[:40])
    with pytest.raises(SandboxWorkDirError, match="index"):
        await _run(fake_docker, tmp_repo, "echo two >> README.txt\n")
    assert not any(c[0] == "run" for c in fake_docker.calls())


async def test_a_symbolic_link_is_a_link_in_the_patch_and_its_target_is_not_read(
    tmp_repo: Path, tmp_path: Path, fake_docker: FakeDocker
):  # CORE-19
    outside = tmp_path / "outside.txt"
    outside.write_text("HOST-SECRET\n")
    result = await _run(fake_docker, tmp_repo, f'ln -s "{outside}" leak\n')
    assert "new file mode 120000" in result.patch
    assert f"+{outside}" in result.patch
    assert "HOST-SECRET" not in result.patch


async def test_the_per_file_cap_fails_the_result(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(snapshot, "MAX_FILE_BYTES", 100)
    with pytest.raises(SandboxWorkDirError, match="per-file"):
        await _run(fake_docker, tmp_repo, "head -c 500 /dev/zero | tr '\\0' a > big\n")


async def test_the_total_bytes_cap_fails_the_result(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(snapshot, "MAX_TOTAL_BYTES", 300)
    with pytest.raises(SandboxWorkDirError, match="total"):
        await _run(fake_docker, tmp_repo, "for i in 1 2 3; do head -c 200 /dev/zero > f$i; done\n")


async def test_the_directory_count_cap_fails_the_result(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(snapshot, "MAX_DIRS", 3)
    with pytest.raises(SandboxWorkDirError, match="directories"):
        await _run(fake_docker, tmp_repo, "mkdir a b c d e\n")


async def test_the_depth_cap_fails_the_result(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(snapshot, "MAX_DEPTH", 3)
    with pytest.raises(SandboxWorkDirError, match="deeply"):
        await _run(fake_docker, tmp_repo, "mkdir -p a/b/c/d/e/f && echo x > a/b/c/d/e/f/g\n")


async def test_the_file_count_cap_names_its_reason(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(snapshot, "MAX_FILES", 3)
    with pytest.raises(SandboxWorkDirError, match="too many files"):
        await _run(fake_docker, tmp_repo, "for i in 1 2 3 4 5; do echo $i > f$i; done\n")


async def test_a_host_git_that_hangs_is_killed_and_reported(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(runner, "GIT_TIMEOUT_S", 0.0001)
    with pytest.raises(SandboxWorkDirError, match="timed out"):
        await _run(fake_docker, tmp_repo, "true\n")


def test_an_old_git_is_refused_with_a_typed_error(monkeypatch: pytest.MonkeyPatch):
    runner.check_git_version.cache_clear()
    fake = subprocess.CompletedProcess([], 0, stdout="git version 2.30.2\n")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: fake)
    try:
        with pytest.raises(SandboxEnvironmentError, match="2.32"):
            runner.check_git_version()
    finally:
        runner.check_git_version.cache_clear()


def test_the_installed_git_is_new_enough():
    assert runner.check_git_version()[:2] >= runner.MIN_GIT
