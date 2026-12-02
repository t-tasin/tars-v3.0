"""Making a checkout writable by the sandbox user without root, and refusing an attempt over one
that is not. On Linux a bind mount keeps the host's owners and modes, so the container's user
could create files in the work directory but not change the files already in it."""

import os
import stat
from pathlib import Path

import pytest

from tars.sandbox import snapshot, workdir
from tars.sandbox.runner import SandboxWorkDirError, SkippedPath, run_attempt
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
    (repo / "run.sh").chmod(0o755)
    (repo / "src").mkdir(mode=0o755)
    (repo / "src" / "a.py").write_text("a\n")
    (repo / "src" / "a.py").chmod(0o644)
    (repo / ".git").mkdir(mode=0o755)
    (repo / ".git" / "config").write_text("[core]\n")
    (repo / ".git" / "config").chmod(0o644)
    return repo


# ---- the helper ----


def test_prepare_adds_write_for_others_where_they_can_already_read(checkout: Path):
    problems = prepare_work_dir(checkout)
    assert problems == []
    assert _mode(checkout) == 0o757
    assert _mode(checkout / "README.txt") == 0o646
    assert _mode(checkout / "run.sh") == 0o757
    assert _mode(checkout / "src") == 0o757
    assert _mode(checkout / "src" / "a.py") == 0o646  # no execute where the owner has none


PRIVATE_FILES = [0o600, 0o400, 0o640, 0o200, 0o620]
PRIVATE_DIRS = [0o700, 0o750, 0o751, 0o754]


@pytest.mark.parametrize("mode", PRIVATE_FILES, ids=oct)
def test_prepare_leaves_a_file_others_cannot_read_and_reports_it(checkout: Path, mode: int):
    """A file closed to others (a `.env`, a key; group-readable counts as closed: others still
    cannot read it) is never handed to the sandbox user."""
    secret = checkout / ".env"
    secret.write_text("TOKEN=x\n")
    secret.chmod(mode)
    problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    assert _mode(secret) == mode
    assert "others cannot read" in problems[".env"]
    assert _mode(checkout / "README.txt") == 0o646  # the rest is still prepared


@pytest.mark.parametrize("mode", PRIVATE_DIRS, ids=oct)
def test_prepare_leaves_a_directory_others_cannot_enter_and_does_not_go_in(
    checkout: Path, mode: int
):
    keys = checkout / "keys"
    keys.mkdir()
    (keys / "id").write_text("k")
    (keys / "id").chmod(0o644)
    keys.chmod(mode)
    try:
        problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
        assert _mode(keys) == mode
        assert "others cannot read" in problems["keys"]
        keys.chmod(0o700)
        assert _mode(keys / "id") == 0o644  # not entered
    finally:
        keys.chmod(0o755)


def test_the_check_says_private_entries_look_private(checkout: Path):
    (checkout / ".env").write_text("TOKEN=x\n")
    (checkout / ".env").chmod(0o600)
    (checkout / "keys").mkdir(mode=0o700)
    prepare_work_dir(checkout)
    with pytest.raises(SandboxWorkDirError) as err:
        check_work_dir(checkout)
    text = str(err.value)
    assert "'.env'" in text and "'keys'" in text
    assert "look private" in text and "remove them" in text
    assert "prepare_work_dir" not in text  # running the helper again would not change them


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
    # open to others, closed to the owner: the host itself cannot open these
    (checkout / "closed").mkdir()
    (checkout / "closed" / "f").write_text("x")
    (checkout / "closed").chmod(0o005)
    (checkout / "noread").write_text("x")
    (checkout / "noread").chmod(0o004)
    try:
        problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    finally:
        (checkout / "closed").chmod(0o755)
    assert problems["closed"].startswith("cannot open")
    assert problems["noread"].startswith("cannot open")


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


# ---- what the mode bits show beyond read and write ----


def test_check_refuses_a_sticky_directory_holding_entries_others_own(checkout: Path):
    """In a sticky directory only the owner of an entry (or of the directory) may remove or
    rename it, so uid 10001 could edit but never delete the caller's file there."""
    shared = checkout / "shared"
    shared.mkdir()
    (shared / "f.txt").write_text("x")
    prepare_work_dir(checkout)
    shared.chmod(0o1777)
    with pytest.raises(SandboxWorkDirError, match="sticky") as err:
        check_work_dir(checkout)
    assert "shared/f.txt (in a sticky directory)" in str(err.value)


def test_check_accepts_an_empty_sticky_directory(checkout: Path):
    prepare_work_dir(checkout)
    (checkout / "drop").mkdir()
    (checkout / "drop").chmod(0o1777)
    check_work_dir(checkout)


def _stat(uid: int, mode: int) -> os.stat_result:
    return os.stat_result((mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))


@pytest.mark.parametrize(
    ("directory_owner", "entry_owner", "sticky", "blocks"),
    [
        (1000, 1000, True, True),
        (SANDBOX_UID, 1000, True, False),  # the directory's owner may remove any entry
        (1000, SANDBOX_UID, True, False),  # an entry's owner may remove it
        (1000, 1000, False, False),
    ],
)
def test_the_sticky_rule_exempts_what_uid_10001_owns(
    directory_owner: int, entry_owner: int, sticky: bool, blocks: bool
):
    """Owners other than the caller need root to make, so the rule is shown on stat values."""
    entry = workdir._Entry(
        dfd=-1,
        name="f",
        path="d/f",
        st=_stat(entry_owner, stat.S_IFREG | 0o666),
        parent=_stat(directory_owner, stat.S_IFDIR | (0o1777 if sticky else 0o777)),
        fd=None,
        problem="",
    )
    assert workdir._sticky_blocks(entry) is blocks


def test_prepare_leaves_a_private_work_directory_alone_and_says_so(checkout: Path):
    checkout.chmod(0o700)
    before = {p: _mode(p) for p in [checkout, *checkout.rglob("*")]}
    assert prepare_work_dir(checkout) == [SkippedPath("", workdir.CLOSED_TO_OTHERS)]
    assert {p: _mode(p) for p in [checkout, *checkout.rglob("*")]} == before


def test_check_judges_the_work_directory_itself(checkout: Path):
    prepare_work_dir(checkout)
    checkout.chmod(0o755)
    with pytest.raises(SandboxWorkDirError, match="'\\.'"):
        check_work_dir(checkout)


# ---- the walk's guards, each on its own ----


def test_an_entry_on_another_file_system_is_not_entered_or_changed(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
):
    """A real mount inside the checkout needs root (or a disk image on macOS), so the walk is
    told the checkout's own device is a different one: every entry then looks mounted."""
    monkeypatch.setattr(workdir, "_device", lambda fd: -1)
    problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    assert "another file system" in problems["README.txt"]
    assert _mode(checkout / "README.txt") == 0o644
    with pytest.raises(SandboxWorkDirError, match="another file system"):
        check_work_dir(checkout)


def _swap_before_open(monkeypatch: pytest.MonkeyPatch, name: str, swap) -> None:
    """Replace the entry `name` just before the walk opens it, as a racing process could."""
    real_open = os.open
    done = []

    def racing_open(path, flags, mode=0o777, *, dir_fd=None):
        if path == name and dir_fd is not None and not done:
            done.append(True)
            swap()
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", racing_open)


def test_a_directory_swapped_before_it_is_opened_is_left_alone(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
):
    other = checkout.parent / "other"
    other.mkdir(mode=0o755)

    def swap() -> None:
        (checkout / "src").rename(checkout.parent / "src-old")
        other.rename(checkout / "src")

    _swap_before_open(monkeypatch, "src", swap)
    problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    assert "changed while being read" in problems["src"]
    assert _mode(checkout / "src") == 0o755


def test_a_file_swapped_before_it_is_opened_is_left_alone(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
):
    other = checkout.parent / "other.txt"
    other.write_text("not from the listing")
    other.chmod(0o644)

    def swap() -> None:
        (checkout / "README.txt").rename(checkout.parent / "readme-old")
        other.rename(checkout / "README.txt")

    _swap_before_open(monkeypatch, "README.txt", swap)
    problems = {p.path: p.reason for p in prepare_work_dir(checkout)}
    assert "changed while being read" in problems["README.txt"]
    assert _mode(checkout / "README.txt") == 0o644


@pytest.mark.parametrize("which", ["prepare", "check"])
def test_the_walk_has_a_deadline(checkout: Path, monkeypatch: pytest.MonkeyPatch, which: str):
    prepare_work_dir(checkout)
    monkeypatch.setattr(snapshot, "SNAPSHOT_TIMEOUT_S", 0.0)
    with pytest.raises(SandboxWorkDirError, match="too much time"):
        (prepare_work_dir if which == "prepare" else check_work_dir)(checkout)


@pytest.mark.parametrize("which", ["prepare", "check"])
def test_the_walk_has_a_depth_cap(checkout: Path, monkeypatch: pytest.MonkeyPatch, which: str):
    (checkout / "a" / "b" / "c" / "d").mkdir(parents=True)
    prepare_work_dir(checkout)
    monkeypatch.setattr(snapshot, "MAX_DEPTH", 2)
    with pytest.raises(SandboxWorkDirError, match="deeply"):
        (prepare_work_dir if which == "prepare" else check_work_dir)(checkout)


@pytest.mark.parametrize("which", ["prepare", "check"])
def test_the_walk_has_a_directory_cap(checkout: Path, monkeypatch: pytest.MonkeyPatch, which: str):
    for name in ("a", "b", "c"):
        (checkout / name).mkdir()
    prepare_work_dir(checkout)
    monkeypatch.setattr(snapshot, "MAX_DIRS", 2)
    with pytest.raises(SandboxWorkDirError, match="too many directories"):
        (prepare_work_dir if which == "prepare" else check_work_dir)(checkout)


# ---- a caller that is itself the sandbox user ----


@pytest.fixture
def caller_is_sandbox_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owner's bits would apply to the attempt for every entry the caller owns, so a 0600
    `.env` would be the attempt's to read, and no mode could keep it out."""
    monkeypatch.setattr(os, "geteuid", lambda: SANDBOX_UID)


@pytest.mark.usefixtures("caller_is_sandbox_user")
def test_prepare_refuses_a_caller_running_as_the_sandbox_user(checkout: Path):
    (checkout / ".env").write_text("SECRET=1\n")
    (checkout / ".env").chmod(0o600)
    before = {p: _mode(p) for p in checkout.rglob("*")}
    with pytest.raises(SandboxWorkDirError, match=f"uid {SANDBOX_UID}.*must not run as"):
        prepare_work_dir(checkout)
    assert {p: _mode(p) for p in checkout.rglob("*")} == before


@pytest.mark.usefixtures("caller_is_sandbox_user")
def test_check_refuses_a_caller_running_as_the_sandbox_user(checkout: Path):
    with pytest.raises(SandboxWorkDirError, match=f"uid {SANDBOX_UID}.*must not run as"):
        check_work_dir(checkout)


async def test_an_attempt_by_a_caller_running_as_the_sandbox_user_is_refused_first(
    checkout: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    prepare_work_dir(checkout)
    monkeypatch.setattr(os, "geteuid", lambda: SANDBOX_UID)
    with pytest.raises(SandboxWorkDirError, match="must not run as"):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=checkout, command=["true"]
        )
    assert fake_docker.calls() == []
