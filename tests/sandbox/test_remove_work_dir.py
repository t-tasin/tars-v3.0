"""Removing a work directory after an attempt. On Linux what the attempt created belongs to uid
10001 (a 0755 directory of its own cannot be emptied by the caller), so a throwaway container
running as that user empties the tree first and the host removes what is left. Here the stand-in
docker client plays the container: its script runs in the work directory as the host user."""

import json
import os
from pathlib import Path

import pytest

from tars.sandbox import runner
from tars.sandbox.runner import (
    SandboxEnvironmentError,
    SandboxWorkDirError,
    remove_work_dir,
)
from tests.sandbox.conftest import FakeDocker


def _run_call(fake: FakeDocker) -> list[str]:
    return next(c for c in fake.calls() if c[0] == "run")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    (work / "a" / "b").mkdir(parents=True)
    (work / "a" / "b" / "f.txt").write_text("x")
    (work / "top.txt").write_text("y")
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
    assert f"type=bind,src={tree},dst=/work" in call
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
