"""The host reads a hostile directory with bounded time, memory and result size, and the names
git would treat as its own directory never reach the patch."""

import os
import time
from pathlib import Path

import pytest

from tars.sandbox import snapshot
from tars.sandbox.runner import SandboxWorkDirError, run_attempt
from tars.sandbox.snapshot import IgnoreRules, is_git_like
from tars.sandbox.workdir import prepare_work_dir
from tests.sandbox.conftest import FakeDocker
from tests.sandbox.test_snapshot import TOKEN, _files, _git, _run, _skipped

BOUND_S = 20


def _take(
    root: Path, tmp_path: Path, *, learn: bool = True, ignore: IgnoreRules | None = None, **kw
):
    objects = tmp_path / "objects"
    objects.mkdir(exist_ok=True)
    return snapshot.snapshot(root, objects, ignore or IgnoreRules(), learn=learn, **kw)


def _fifos(directory: Path, count: int, prefix: str = "p") -> None:
    for i in range(count):
        os.mkfifo(directory / f"{prefix}{i}")


def test_many_pipes_in_one_directory_hit_the_entry_cap_quickly(tmp_path: Path):
    work = tmp_path / "w"
    work.mkdir()
    _fifos(work, 3000)
    started = time.monotonic()
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        _take(work, tmp_path, max_entries=1000)
    assert time.monotonic() - started < BOUND_S


def test_many_ignored_files_count_against_the_same_cap(tmp_path: Path):
    work = tmp_path / "w"
    work.mkdir()
    (work / ".gitignore").write_text("*.log\n")
    for i in range(3000):
        (work / f"f{i}.log").write_text("x")
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        _take(work, tmp_path, max_entries=1000)


def test_a_directory_of_unreadable_and_odd_entries_counts_too(tmp_path: Path):
    work = tmp_path / "w"
    work.mkdir()
    for i in range(300):
        (work / f"l{i}").symlink_to("target")
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        _take(work, tmp_path, max_entries=100)


def test_entries_are_counted_while_listing_not_after(tmp_path: Path, monkeypatch):
    """The cap fires after about `max_entries` entries were looked at, not after all of them."""
    work = tmp_path / "w"
    work.mkdir()
    _fifos(work, 2000)
    seen = 0
    real_scandir = os.scandir

    class Counting:
        def __init__(self, it):
            self.it = it

        def __enter__(self):
            self.it.__enter__()
            return self

        def __exit__(self, *a):
            return self.it.__exit__(*a)

        def __iter__(self):
            return self

        def __next__(self):
            nonlocal seen
            entry = next(self.it)
            seen += 1
            return entry

    monkeypatch.setattr(snapshot.os, "scandir", lambda fd: Counting(real_scandir(fd)))
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        _take(work, tmp_path, max_entries=100)
    assert seen <= 101


def test_the_skipped_list_is_bounded_and_counts_the_rest(tmp_path: Path):
    work = tmp_path / "w"
    work.mkdir()
    _fifos(work, 200)
    _, skipped = _take(work, tmp_path, max_skipped=10)
    assert len(skipped) == 11
    assert all("special file" in s.reason for s in skipped[:10])
    assert "190" in skipped[-1].reason


def test_a_snapshot_past_its_deadline_fails_with_a_typed_error(tmp_path: Path):
    work = tmp_path / "w"
    work.mkdir()
    for i in range(50):
        (work / f"f{i}").write_text("x")
    with pytest.raises(SandboxWorkDirError, match="time"):
        _take(work, tmp_path, deadline_s=0.0)


def test_the_default_limits_are_finite():
    assert 0 < snapshot.MAX_ENTRIES < 10**7
    assert 0 < snapshot.MAX_SKIPPED <= 10_000
    assert 0 < snapshot.SNAPSHOT_TIMEOUT_S <= 3600


async def test_a_flood_of_pipes_through_run_attempt_ends_with_a_typed_error(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(snapshot, "MAX_ENTRIES", 500)
    started = time.monotonic()
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        await _run(fake_docker, tmp_repo, "for i in $(seq 1 800); do mkfifo q$i; done\n")
    assert time.monotonic() - started < BOUND_S


async def test_skips_made_before_the_attempt_are_reported(tmp_repo: Path, fake_docker: FakeDocker):
    os.mkfifo(tmp_repo / "old-pipe")
    result = await _run(fake_docker, tmp_repo, "rm old-pipe; echo c >> README.txt\n")
    reasons = _skipped(result)
    assert "old-pipe" in reasons
    assert "before the attempt" in reasons["old-pipe"]


# ---- names git treats as its own directory ----

LOOKALIKES = [
    ".git",
    ".GIT",
    ".Git",
    ".git.",
    ".git ",
    ".git. .",
    ".gi‌t",  # zero-width non-joiner
    ".gi‍t",  # zero-width joiner
    ".git﻿",
    ".g​it",
    "git~1",
    "GIT~1",
    ".git::$INDEX_ALLOCATION",
]


@pytest.mark.parametrize("name", LOOKALIKES, ids=lambda n: n.encode("unicode_escape").decode())
def test_names_that_other_filesystems_read_as_git_are_recognised(name: str):
    assert is_git_like(name)


@pytest.mark.parametrize(
    "name", ["git", ".gitignore", ".github", "x.git", ".gitx", "gitt~1", "digit", ".gi t"]
)
def test_ordinary_names_are_not_git_like(name: str):
    assert not is_git_like(name)


@pytest.mark.parametrize("name", LOOKALIKES[1:], ids=lambda n: n.encode("unicode_escape").decode())
async def test_a_lookalike_never_reaches_the_patch_and_keeps_tracked_siblings(
    tmp_repo: Path, fake_docker: FakeDocker, name: str
):
    (tmp_repo / "src").mkdir()
    (tmp_repo / "src" / "app.py").write_text("one\n")
    _git(tmp_repo, "add", "-A")
    _git(tmp_repo, "commit", "-qm", "src")
    prepare_work_dir(tmp_repo)
    fake_docker.sandbox_runs(
        # single quotes: the shell must not expand the `$` in a stream-style name
        f"mkdir './{name}' './{name}/hooks'; echo evil > './{name}/hooks/post'\n"
        f"mkdir './src/{name}'; echo evil > './src/{name}/f'\n"
        f"mkdir -p fresh; echo y > './fresh/{name}'; echo s > fresh/ok.txt\n"
        "echo two >> src/app.py\n"
    )
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert "evil" not in result.patch
    assert "hooks" not in result.patch
    assert name not in result.patch
    assert _files(result) == {"src/app.py"}  # tracked file edited; `fresh` is a nested repository
    assert "deleted file" not in result.patch
    assert f"src/{name}" in _skipped(result)


async def test_an_entry_named_like_git_does_not_drop_tracked_siblings(
    tmp_repo: Path, fake_docker: FakeDocker
):
    (tmp_repo / "src").mkdir()
    (tmp_repo / "src" / "app.py").write_text("one\n")
    (tmp_repo / "src" / "lib.py").write_text("lib\n")
    _git(tmp_repo, "add", "-A")
    _git(tmp_repo, "commit", "-qm", "src")
    prepare_work_dir(tmp_repo)
    result = await _run(fake_docker, tmp_repo, "echo x > src/.GIT; echo two >> src/app.py\n")
    assert _files(result) == {"src/app.py"}
    assert "deleted file" not in result.patch
    assert "src/.GIT" in _skipped(result)


async def test_an_untracked_directory_holding_a_git_directory_is_still_a_nested_repository(
    tmp_repo: Path, fake_docker: FakeDocker
):
    result = await _run(
        fake_docker, tmp_repo, "mkdir -p deep && mkdir deep/.git && echo s > deep/f\n"
    )
    assert _skipped(result)["deep"] == "nested repository"
    assert "b/deep" not in result.patch
