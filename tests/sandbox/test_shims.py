"""The database-command shims, run on this machine against a stand-in for the real tool."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SHIMS = Path(__file__).resolve().parents[2] / "deploy/images/sandbox/shims"
MESSAGE = "blocked by sandbox: database commands are not allowed"
TOOLS = ["prisma", "npx", "pnpm", "yarn"]


@pytest.fixture
def shim_env(tmp_path: Path) -> dict[str, str]:
    """A shim directory first on PATH, then a directory of 'real' tools that print their argv."""
    shims, real = tmp_path / "shims", tmp_path / "real"
    shims.mkdir()
    real.mkdir()
    for tool in TOOLS:
        shutil.copy(SHIMS / tool, shims / tool)
        target = real / tool
        target.write_text(f'#!/bin/sh\necho "real {tool} $@"\n')
        target.chmod(target.stat().st_mode | stat.S_IXUSR)
    return {"PATH": f"{shims}:{real}:/usr/bin:/bin"}


def _run(env: dict[str, str], *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env={**os.environ, **env})


def test_the_four_shims_are_the_same_script():  # CORE-18
    assert len({(SHIMS / t).read_text() for t in TOOLS}) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["prisma", "migrate", "dev"],
        ["prisma", "db", "push"],
        ["prisma", "--schema", "x.prisma", "migrate", "dev"],
        ["npx", "prisma", "migrate", "reset", "--force"],
        ["npx", "--yes", "prisma@5", "db", "push"],
        ["pnpm", "prisma", "db", "push"],
        ["yarn", "prisma", "migrate", "deploy"],
        ["env", "prisma", "migrate", "dev"],
    ],
    ids=" ".join,
)
def test_database_commands_are_refused_with_126(shim_env, argv):  # CORE-18
    r = _run(shim_env, *argv)
    assert r.returncode == 126
    assert MESSAGE in r.stderr
    assert "real" not in r.stdout


@pytest.mark.parametrize(
    "argv",
    [["prisma", "generate"], ["npx", "tsc", "--noEmit"], ["pnpm", "install"], ["yarn", "test"]],
    ids=" ".join,
)
def test_other_commands_reach_the_real_tool(shim_env, argv):  # CORE-18
    r = _run(shim_env, *argv)
    assert r.returncode == 0
    assert r.stdout.strip() == f"real {argv[0]} {' '.join(argv[1:])}"


def test_a_shim_without_a_real_tool_fails_clearly(shim_env):
    env = {"PATH": shim_env["PATH"].split(":")[0] + ":/usr/bin:/bin"}
    r = _run(env, "yarn", "install")
    assert r.returncode == 127
    assert "not installed" in r.stderr


def test_invoked_as_dot_slash_from_inside_its_own_directory_it_does_not_loop(shim_env):
    shims = Path(shim_env["PATH"].split(":")[0])
    r = subprocess.run(
        ["./prisma", "generate"],
        cwd=shims,
        capture_output=True,
        text=True,
        env={**os.environ, **shim_env},
        timeout=20,
    )
    assert r.returncode == 0
    assert r.stdout.strip() == "real prisma generate"


def test_a_shim_reached_through_a_link_or_relative_path_entry_does_not_loop(shim_env, tmp_path):
    shims = Path(shim_env["PATH"].split(":")[0])
    (tmp_path / "alias1").symlink_to(shims)
    (tmp_path / "alias2").symlink_to(shims)
    env = {"PATH": f"{tmp_path / 'alias1'}:{tmp_path / 'alias2'}:.:{shim_env['PATH']}"}
    r = subprocess.run(
        ["prisma", "generate"],
        cwd=shims,
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=20,
    )
    assert r.returncode == 0 and r.stdout.strip() == "real prisma generate"
