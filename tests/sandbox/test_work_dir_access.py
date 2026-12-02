"""Making a checkout writable by the sandbox user without root, and refusing an attempt over one
that is not. On Linux a bind mount keeps the host's owners and modes, so the container's user
could create files in the work directory but not change the files already in it."""

import os
import stat
from pathlib import Path

import pytest

from tars.sandbox import snapshot
from tars.sandbox.runner import SandboxWorkDirError, run_attempt
from tars.sandbox.workdir import (
    SANDBOX_GID,
    SANDBOX_UID,
    check_work_dir,
    prepare_work_dir,
    writable_by_sandbox,
)
from tests.sandbox.conftest import FakeDocker

TOKEN = "tars_rt_0123456789abcdef"


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.fixture
def private(tmp_path: Path) -> Path:
    """A directory only this user can enter, to hold a checkout."""
    parent = tmp_path / "private"
    parent.mkdir()
    parent.chmod(0o700)
    return parent


@pytest.fixture
def checkout(private: Path) -> Path:
    repo = private / "repo"
    repo.mkdir(mode=0o755)
    (repo / "README.txt").write_text("hello\n")
    (repo / "README.txt").chmod(0o644)
    (repo / "run.sh").write_text("#!/bin/sh\n")
    (repo / "run.sh").chmod(0o750)
    (repo / "src").mkdir(mode=0o750)
    (repo / "src" / "a.py").write_text("a\n")
    (repo / "src" / "a.py").chmod(0o600)
    (repo / ".git").mkdir(mode=0o755)
    (repo / ".git" / "config").write_text("[core]\n")
    (repo / ".git" / "config").chmod(0o644)
    return repo


# ---- the helper ----


def test_prepare_gives_others_read_and_write_and_keeps_the_rest(checkout: Path):
    problems = prepare_work_dir(checkout)
    assert problems == []
    assert _mode(checkout) == 0o757
    assert _mode(checkout / "README.txt") == 0o646
    assert _mode(checkout / "run.sh") == 0o757  # execute for others because the owner has it
    assert _mode(checkout / "src") == 0o757
    assert _mode(checkout / "src" / "a.py") == 0o606  # no execute where the owner has none


def test_prepare_leaves_the_git_directory_as_it_is(checkout: Path):
    prepare_work_dir(checkout)
    assert _mode(checkout / ".git") == 0o755
    assert _mode(checkout / ".git" / "config") == 0o644


@pytest.mark.parametrize("mode", [0o755, 0o750, 0o705, 0o711, 0o701])
def test_prepare_refuses_a_parent_others_can_enter(checkout: Path, private: Path, mode: int):
    private.chmod(mode)
    with pytest.raises(SandboxWorkDirError, match="0700"):
        prepare_work_dir(checkout)
    assert _mode(checkout / "README.txt") == 0o644


def test_prepare_refuses_a_checkout_that_is_a_link(checkout: Path, private: Path):
    link = private / "link"
    link.symlink_to(checkout)
    with pytest.raises(SandboxWorkDirError):
        prepare_work_dir(link)
    assert _mode(checkout / "README.txt") == 0o644


@pytest.mark.parametrize("path", ["relative/repo", "{private}/x/../repo"])
def test_prepare_refuses_a_path_that_is_not_plain(checkout: Path, private: Path, path: str):
    (private / "x").mkdir()
    with pytest.raises(SandboxWorkDirError, match="plain absolute path"):
        prepare_work_dir(Path(path.format(private=private)))
    assert _mode(checkout / "README.txt") == 0o644


def test_prepare_never_opens_up_a_file_outside_through_a_link(checkout: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("host\n")
    outside.chmod(0o600)
    (checkout / "leak").symlink_to(outside)
    (checkout / "src" / "up").symlink_to("../../../outside.txt")
    prepare_work_dir(checkout)
    assert _mode(outside) == 0o600
    assert (checkout / "leak").is_symlink()


def test_prepare_never_opens_up_a_directory_outside_through_a_link(checkout: Path, tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    (outside / "secret").write_text("x")
    (outside / "secret").chmod(0o600)
    (checkout / "leakdir").symlink_to(outside)
    (checkout / "src" / "parent").symlink_to("..")
    prepare_work_dir(checkout)
    assert _mode(outside) == 0o700
    assert _mode(outside / "secret") == 0o600


def test_prepare_leaves_a_file_with_other_hard_links_and_reports_it(checkout: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("host\n")
    outside.chmod(0o600)
    os.link(outside, checkout / "hard.txt")
    problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    assert _mode(outside) == 0o600
    assert "hard.txt" in problems and "link" in problems["hard.txt"]


def test_prepare_leaves_setid_files_and_special_files_and_reports_them(checkout: Path):
    (checkout / "tool").write_text("x")
    (checkout / "tool").chmod(0o4755)
    os.mkfifo(checkout / "pipe")
    problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    assert _mode(checkout / "tool") == 0o4755
    assert {"tool", "pipe"} <= set(problems)


def test_prepare_reports_what_it_could_not_open(checkout: Path):
    (checkout / "closed").mkdir()
    (checkout / "closed" / "f").write_text("x")
    (checkout / "closed").chmod(0o000)
    (checkout / "noread").write_text("x")
    (checkout / "noread").chmod(0o200)
    try:
        problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    finally:
        (checkout / "closed").chmod(0o755)
    assert "cannot" in problems["closed"] and "cannot" in problems["noread"]


def test_prepare_is_bounded_like_the_snapshot(checkout: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(snapshot, "MAX_ENTRIES", 3)
    for i in range(5):
        (checkout / f"f{i}").write_text("x")
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        prepare_work_dir(checkout)


# ---- the judgment by owner and mode ----


@pytest.mark.parametrize(
    ("uid", "gid", "mode", "is_dir", "expected"),
    [
        (SANDBOX_UID, 1, 0o600, False, True),  # owner with read and write
        (SANDBOX_UID, 1, 0o406, False, False),  # the owner's bits decide, not the others'
        (SANDBOX_UID, 1, 0o700, True, True),
        (SANDBOX_UID, 1, 0o600, True, False),  # a directory needs search too
        (1000, SANDBOX_GID, 0o660, False, True),  # group 10001 with read and write
        (1000, SANDBOX_GID, 0o606, False, False),  # the group's bits decide, not the others'
        (1000, 1000, 0o646, False, True),  # others with read and write
        (1000, 1000, 0o644, False, False),
        (1000, 1000, 0o642, False, False),  # write without read is not enough to edit
        (1000, 1000, 0o757, True, True),
        (1000, 1000, 0o756, True, False),
        (0, 0, 0o666, False, True),
    ],
)
def test_writable_by_sandbox(uid: int, gid: int, mode: int, is_dir: bool, expected: bool):
    assert writable_by_sandbox(uid, gid, mode, is_dir=is_dir) is expected


# ---- the check before an attempt ----


def test_check_accepts_a_prepared_checkout(checkout: Path):
    prepare_work_dir(checkout)
    check_work_dir(checkout)


def test_check_refuses_a_checkout_that_was_not_prepared(checkout: Path):
    with pytest.raises(SandboxWorkDirError, match=str(SANDBOX_UID)) as err:
        check_work_dir(checkout)
    assert "prepare_work_dir" in str(err.value)


def test_check_names_a_directory_made_after_preparing(checkout: Path):
    prepare_work_dir(checkout)
    (checkout / "later").mkdir(mode=0o755)
    with pytest.raises(SandboxWorkDirError, match="later"):
        check_work_dir(checkout)


def test_check_does_not_judge_links_or_the_git_directory(checkout: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    outside.chmod(0o600)
    (checkout / "leak").symlink_to(outside)
    prepare_work_dir(checkout)
    check_work_dir(checkout)
    assert _mode(outside) == 0o600


def test_check_refuses_what_it_cannot_look_into(checkout: Path):
    prepare_work_dir(checkout)
    (checkout / "src").chmod(0o007)
    try:
        with pytest.raises(SandboxWorkDirError, match="src"):
            check_work_dir(checkout)
    finally:
        (checkout / "src").chmod(0o757)


def test_check_is_bounded_like_the_snapshot(checkout: Path, monkeypatch: pytest.MonkeyPatch):
    prepare_work_dir(checkout)
    monkeypatch.setattr(snapshot, "MAX_ENTRIES", 2)
    with pytest.raises(SandboxWorkDirError, match="too many entries"):
        check_work_dir(checkout)


async def test_an_attempt_over_a_checkout_that_was_not_prepared_is_refused_first(
    checkout: Path, fake_docker: FakeDocker
):  # CORE-19
    with pytest.raises(SandboxWorkDirError, match=str(SANDBOX_UID)):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=checkout, command=["true"]
        )
    assert fake_docker.calls() == []  # no network, forwarder or container was created


async def test_an_attempt_over_a_prepared_checkout_runs(checkout: Path, fake_docker: FakeDocker):
    prepare_work_dir(checkout)
    fake_docker.edit_work_dir_with("changed")
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=checkout, command=["true"]
    )
    assert "+changed" in result.patch
