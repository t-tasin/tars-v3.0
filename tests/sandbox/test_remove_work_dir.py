"""Removing a work directory after an attempt. On Linux what the attempt created belongs to uid
10001 (a 0755 directory of its own cannot be emptied by the caller), so a throwaway container
running as that user empties the tree first and the host removes what is left. Here the stand-in
docker client plays the container: its script runs in the work directory as the host user."""

import json
import os
from pathlib import Path

import pytest

from tars.sandbox import runner, snapshot, workdir
from tars.sandbox.runner import (
    SandboxEnvironmentError,
    SandboxWorkDirError,
    remove_work_dir,
)
from tars.sandbox.workdir import prepare_work_dir
from tests.sandbox.conftest import FakeDocker


def _real(path: Path) -> str:
    return os.path.realpath(path)


def _run_call(fake: FakeDocker) -> list[str]:
    return next(c for c in fake.calls() if c[0] == "run")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A work directory as an attempt leaves it: prepared, in a private parent (pytest's
    `tmp_path` is mode 0700)."""
    work = tmp_path / "work"
    (work / "a" / "b").mkdir(parents=True)
    (work / "a" / "b" / "f.txt").write_text("x")
    (work / "top.txt").write_text("y")
    assert prepare_work_dir(work) == []
    return work


async def test_the_tree_is_emptied_in_a_locked_down_container_then_removed(
    tree: Path, fake_docker: FakeDocker
):
    fake_docker.sandbox_runs("rm -rf a\n")
    assert await remove_work_dir(fake_docker.settings, tree) == []
    assert not tree.exists()  # noqa: ASYNC240
    call = _run_call(fake_docker)
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pull=never",
    ):
        assert flag in call, flag
    assert call[call.index("--user") + 1] == "10001:10001"
    assert f"type=bind,src={tree},dst=/work,bind-recursive=disabled" in call
    assert "tars.sandbox=cleanup" in call
    for limit in ("--pids-limit", "--memory", "--cpus"):
        assert limit in call
    assert call[call.index("--") + 2] == "timeout"
    # the container is removed by name whatever happened
    name = call[call.index("--name") + 1]
    assert ["rm", "-f", name] in fake_docker.calls()


@pytest.mark.parametrize("shape", ["relative", "dotdot", "link", "file", "missing"])
async def test_paths_the_other_helpers_refuse_are_refused_first(
    tree: Path, tmp_path: Path, fake_docker: FakeDocker, shape: str
):
    (tmp_path / "x").mkdir()
    (tmp_path / "link").symlink_to(tree)
    (tmp_path / "file").write_text("f")
    path = {
        "relative": Path("work"),
        "dotdot": tmp_path / "x" / ".." / "work",
        "link": tmp_path / "link",
        "file": tmp_path / "file",
        "missing": tmp_path / "missing",
    }[shape]
    with pytest.raises(SandboxWorkDirError):
        await remove_work_dir(fake_docker.settings, path)
    assert fake_docker.calls() == []
    assert tree.exists()  # noqa: ASYNC240


async def test_an_engine_that_is_not_accepted_for_attempts_is_not_used_either(
    tree: Path, fake_docker: FakeDocker
):
    fake_docker.reports_version(
        json.dumps({"Components": [{"Name": "Engine", "Version": "24.0.9"}]})
    )
    with pytest.raises(SandboxEnvironmentError, match="25.0.5"):
        await remove_work_dir(fake_docker.settings, tree)
    assert [c[0] for c in fake_docker.calls()] == ["version"]
    assert tree.exists()  # noqa: ASYNC240


async def test_the_host_never_follows_a_link_out_of_the_tree(
    tree: Path, tmp_path: Path, fake_docker: FakeDocker
):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (tree / "leak").symlink_to(outside)
    (tree / "a" / "up").symlink_to("../..")
    (tree / "file-leak").symlink_to(outside / "keep.txt")
    assert await remove_work_dir(fake_docker.settings, tree) == []
    assert not tree.exists()  # noqa: ASYNC240
    assert (outside / "keep.txt").read_text() == "keep"


async def test_what_cannot_be_removed_is_reported(tree: Path, fake_docker: FakeDocker):
    locked = tree / "locked"
    locked.mkdir()
    (locked / "stuck.txt").write_text("s")
    locked.chmod(0o555)
    try:
        problems = await remove_work_dir(fake_docker.settings, tree)
    finally:
        locked.chmod(0o755)
    assert any("locked/stuck.txt" in p.path for p in problems), problems
    assert tree.exists()  # noqa: ASYNC240


async def test_a_container_that_does_not_finish_is_removed_and_reported(
    tree: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(runner, "CLEANUP_TIMEOUT_S", 0.2)
    monkeypatch.setattr(runner, "CLEANUP_GRACE_S", 0.3)
    fake_docker.hang()
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert any("did not finish" in p.reason for p in problems), problems
    name = _run_call(fake_docker)[_run_call(fake_docker).index("--name") + 1]
    assert ["rm", "-f", name] in fake_docker.calls()


async def test_a_container_that_cannot_be_removed_is_an_error(tree: Path, fake_docker: FakeDocker):
    fake_docker.removals_fail()
    with pytest.raises(SandboxEnvironmentError, match="could not be removed"):
        await remove_work_dir(fake_docker.settings, tree)


async def test_a_caller_running_as_the_sandbox_user_is_refused_first(
    tree: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(os, "geteuid", lambda: runner.SANDBOX_UID)
    with pytest.raises(SandboxWorkDirError, match="must not run as"):
        await remove_work_dir(fake_docker.settings, tree)
    assert fake_docker.calls() == []
    assert (tree / "top.txt").exists()  # noqa: ASYNC240


async def test_a_work_directory_replaced_by_a_link_is_reported_as_such(
    tree: Path, tmp_path: Path, fake_docker: FakeDocker
):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    fake_docker.sandbox_runs(f'mv "{tree}" "{tree}.old" && ln -s "{outside}" "{tree}"\n')
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert [p.path for p in problems] == [""]
    assert "is no longer a directory" in problems[0].reason, problems
    assert "Undefined error" not in problems[0].reason
    assert (outside / "keep.txt").read_text() == "keep"
    assert tree.is_symlink()  # noqa: ASYNC240


# ---- only a work directory is removed ----


@pytest.mark.parametrize("mode", [0o750, 0o755, 0o701], ids=oct)
async def test_a_work_directory_whose_parent_others_can_enter_is_refused(
    tree: Path, fake_docker: FakeDocker, mode: int
):
    """`prepare_work_dir` requires the same parent, so a path elsewhere (a home directory, a
    repository root) is the wrong path."""
    tree.parent.chmod(mode)
    try:
        with pytest.raises(SandboxWorkDirError, match="mode 0700"):
            await remove_work_dir(fake_docker.settings, tree)
    finally:
        tree.parent.chmod(0o700)
    assert fake_docker.calls() == []
    assert (tree / "top.txt").exists()  # noqa: ASYNC240


@pytest.mark.parametrize("mode", [0o700, 0o755, 0o775], ids=oct)
async def test_a_directory_no_attempt_could_have_used_is_refused(
    tmp_path: Path, fake_docker: FakeDocker, mode: int
):
    """A work directory is writable by the sandbox user (prepared, or its own); a home or a
    repository root in a private parent is not, so it is not emptied."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id").write_text("k")
    home.chmod(mode)
    with pytest.raises(SandboxWorkDirError, match="not a work directory"):
        await remove_work_dir(fake_docker.settings, home)
    assert fake_docker.calls() == []
    assert (home / ".ssh" / "id").read_text() == "k"  # noqa: ASYNC240


# ---- the clean-up container ----


async def test_the_clean_up_container_has_exactly_the_attempt_bounds(
    tree: Path, fake_docker: FakeDocker
):
    assert await remove_work_dir(fake_docker.settings, tree) == []
    call = _run_call(fake_docker)

    def value(flag: str) -> list[str]:
        return [call[i + 1] for i, a in enumerate(call) if a == flag]

    assert value("--pids-limit") == [str(runner.CLEANUP_PIDS)] == ["64"]
    assert value("--memory") == value("--memory-swap") == [runner.CLEANUP_MEMORY] == ["256m"]
    assert value("--cpus") == [runner.CLEANUP_CPUS] == ["1"]
    assert value("--ulimit") == [f"nofile={runner.NOFILE_LIMIT}:{runner.NOFILE_LIMIT}"]
    assert value("--log-driver") == ["json-file"]
    assert value("--log-opt") == [f"max-size={runner.LOG_MAX_SIZE}", "max-file=1"]
    labels = value("--label")
    assert labels[0] == "tars.sandbox=cleanup"
    assert labels[1].startswith("tars.sandbox.created=") and labels[1].split("=")[1].isdigit()
    assert labels[2:] == list(fake_docker.settings.labels)


async def test_the_caller_labels_reach_the_clean_up_container(tree: Path, fake_docker: FakeDocker):
    """`reap_orphans` finds a clean-up container left by a killed host process by them."""
    settings = fake_docker.settings.model_copy(update={"labels": ("team=a", "job=b")})
    assert await remove_work_dir(settings, tree) == []
    call = _run_call(fake_docker)
    assert [call[i + 1] for i, a in enumerate(call) if a == "--label"][2:] == ["team=a", "job=b"]


async def test_the_clean_up_script_never_follows_a_link_or_crosses_a_mount(
    tree: Path, fake_docker: FakeDocker
):
    """What runs is exactly this command. `find` without -L, -H or -follow does not follow
    links; -xdev keeps it on the work directory's file system; `chmod` is given only the
    directories `find` found. That GNU find in the image behaves so is shown by the escape
    suite, not here."""
    assert await remove_work_dir(fake_docker.settings, tree) == []
    call = _run_call(fake_docker)
    command = call[call.index("--") + 2 :]
    assert command[:5] == ["timeout", f"--kill-after={runner.WALL_CLOCK_GRACE_S}", "--",
                           str(runner.CLEANUP_TIMEOUT_S), "sh"]  # fmt: skip
    script = " ".join(command[6:])  # the stand-in records arguments split on spaces
    assert script == runner.CLEANUP_SCRIPT
    assert runner.CLEANUP_SCRIPT == (
        "find /work -xdev -type d ! -perm -700 -exec chmod u+rwx {} \\; 2>/dev/null; "
        "find /work -xdev -mindepth 1 -depth -delete 2>/dev/null; exit 0"
    )
    for option in (" -L", " -H", "-follow", "--dereference", " -R"):
        assert option not in runner.CLEANUP_SCRIPT, option


async def test_the_work_directory_is_mounted_without_the_mounts_inside_it(
    tree: Path, fake_docker: FakeDocker
):
    """A mount the caller left inside the tree is not visible to the clean-up container."""
    assert await remove_work_dir(fake_docker.settings, tree) == []
    call = _run_call(fake_docker)
    mounts = [call[i + 1] for i, a in enumerate(call) if a == "--mount"]
    assert mounts == [f"type=bind,src={tree},dst=/work,bind-recursive=disabled"]


async def test_a_clean_up_container_that_fails_is_reported(tree: Path, fake_docker: FakeDocker):
    fake_docker.exit_with(3)
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert [p.reason.split(":")[0] for p in problems] == ["the clean-up container failed (exit 3)"]
    assert not tree.exists()  # noqa: ASYNC240


# ---- the host's own removal ----


async def test_the_host_removal_stops_at_the_entry_cap_and_says_so(
    tree: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(snapshot, "MAX_ENTRIES", 2)
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert [p.path for p in problems] == [""]
    assert "more than 2 entries" in problems[0].reason, problems
    assert tree.exists()  # noqa: ASYNC240


async def test_the_host_removal_has_a_deadline_and_says_so(
    tree: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(snapshot, "SNAPSHOT_TIMEOUT_S", 0)
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert [p.path for p in problems] == [""]
    assert "took too much time" in problems[0].reason, problems
    assert tree.exists()  # noqa: ASYNC240


async def test_the_host_removal_leaves_what_is_nested_too_deeply_and_says_so(
    tree: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(snapshot, "MAX_DEPTH", 1)
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert [p.path for p in problems] == ["a/b"]
    assert "deeper than 1" in problems[0].reason
    assert not (tree / "top.txt").exists()  # noqa: ASYNC240


async def test_the_host_removal_does_not_enter_another_file_system(
    tree: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    """Shown by making the tree's own device look different; a real nested mount needs root."""
    monkeypatch.setattr(workdir, "_device", lambda fd: -1)
    problems = await remove_work_dir(fake_docker.settings, tree)
    assert {p.path: p.reason for p in problems} == {
        "a": "on another file system (a mount point); not entered or removed"
    }
    assert (tree / "a" / "b" / "f.txt").exists()  # noqa: ASYNC240
    assert not (tree / "top.txt").exists()  # noqa: ASYNC240


@pytest.mark.parametrize("inside", ["m", "a/with space"])
async def test_a_mount_point_inside_the_work_directory_is_refused_first(
    tree: Path, tmp_path: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch,
    inside: str,
):  # fmt: skip
    """A bind mount of a directory on the same file system has the same device number, so the
    walk cannot tell it from a directory; the kernel's own list of mounts can. Shown with a
    stand-in for that list (escaped the way the kernel escapes it); a real one needs root."""
    point = _real(tree / inside).replace(" ", "\\040")
    listing = tmp_path / "mountinfo"
    listing.write_text(
        "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        f"90 22 8:1 /other {point} rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
    )
    monkeypatch.setattr(workdir, "MOUNTINFO", str(listing))
    with pytest.raises(SandboxWorkDirError, match="mount point") as err:
        await remove_work_dir(fake_docker.settings, tree)
    assert repr(inside) in str(err.value)
    assert fake_docker.calls() == []
    assert (tree / "top.txt").exists()  # noqa: ASYNC240


async def test_mounts_elsewhere_do_not_stop_the_removal(
    tree: Path, tmp_path: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    listing = tmp_path / "mountinfo"
    listing.write_text(
        "22 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
        f"90 22 8:1 / {_real(tree)}-sibling rw - ext4 /dev/sda1 rw\n"
        f"91 22 8:1 / {_real(tree)} rw - ext4 /dev/sda1 rw\n"
    )
    monkeypatch.setattr(workdir, "MOUNTINFO", str(listing))
    assert await remove_work_dir(fake_docker.settings, tree) == []
