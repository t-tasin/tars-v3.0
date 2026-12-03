"""After an attempt the work directory is hostile input: `.git`, links, file names and modes are
written by the sandboxed code. The host must not run anything from it, follow a link in it, or
read outside it. Each attack is carried out by the stand-in container's script."""

import os
import stat
from pathlib import Path

import pytest

from tars.sandbox import runner, snapshot
from tars.sandbox.runner import SandboxWorkDirError, run_attempt
from tars.sandbox.workdir import prepare_work_dir
from tests.sandbox.conftest import FakeDocker

TOKEN = "tars_rt_0123456789abcdef"
LEGIT = "echo changed >> README.txt\n"


@pytest.fixture
def marker(tmp_path: Path) -> Path:
    return tmp_path / "host-marker"


def _evil_script(marker: Path) -> str:
    return f'#!/bin/sh\ntouch "{marker}"\nexit 0\n'


def _install_evil(marker: Path) -> str:
    """Shell that writes the attacker's script into the work directory."""
    return (
        f"cat > evil.sh <<'EOS'\n{_evil_script(marker)}EOS\nchmod +x evil.sh\n"
        f"cp evil.sh .git/evil.sh\n"
    )


ATTACKS = {
    "core.fsmonitor": "printf '[core]\\n\\tfsmonitor = ./evil.sh\\n' >> .git/config\n",
    "diff.external": "printf '[diff]\\n\\texternal = ./evil.sh\\n' >> .git/config\n",
    "core.hooksPath": (
        "mkdir .hooks; cp evil.sh .hooks/post-index-change; cp evil.sh .hooks/pre-commit\n"
        "printf '[core]\\n\\thooksPath = .hooks\\n' >> .git/config\n"
    ),
    "filter driver": (
        "echo '* filter=x' > .gitattributes\n"
        "printf '[filter \"x\"]\\n\\tclean = ./evil.sh\\n\\tsmudge = ./evil.sh\\n' >> .git/config\n"
    ),
    "diff textconv": (
        "echo '* diff=x' > .gitattributes\n"
        "printf '[diff \"x\"]\\n\\ttextconv = ./evil.sh\\n' >> .git/config\n"
    ),
    "include.path": (
        "printf '[core]\\n\\tfsmonitor = ./evil.sh\\n' > .git/evil.cfg\n"
        "printf '[include]\\n\\tpath = evil.cfg\\n' >> .git/config\n"
    ),
    "core.pager and alias": (
        "printf '[core]\\n\\tpager = ./evil.sh\\n\\tsshCommand = ./evil.sh\\n"
        "[alias]\\n\\tdiff = !./evil.sh\\n' >> .git/config\n"
    ),
    "nested repository": (
        "mkdir nested && cd nested && git init -q && echo x > f && git add f\n"
        "git -c user.name=a -c user.email=a@example.com commit -qm c\n"
        "printf '[core]\\n\\tfsmonitor = ../evil.sh\\n' >> .git/config\n"
        "cd .. && echo changed >> nested/f\n"
    ),
    "gitlink and gitdir file": (
        "mkdir sub && echo 'gitdir: ../.git' > sub/.git && echo y > sub/g\n"
        "mkdir link-repo && cd link-repo && git init -q && echo z > f && git add f\n"
        "git -c user.name=a -c user.email=a@example.com commit -qm c\n"
        "printf '[core]\\n\\tfsmonitor = ../evil.sh\\n' >> .git/config\n"
        "cd ..\n"
    ),
}


@pytest.mark.parametrize("attack", ATTACKS, ids=str)
async def test_host_runs_nothing_from_the_work_directory(
    attack: str, tmp_repo: Path, fake_docker: FakeDocker, marker: Path
):  # CORE-19
    fake_docker.sandbox_runs(_install_evil(marker) + ATTACKS[attack] + LEGIT)
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert not marker.exists(), f"the host ran a command written by the attempt: {attack}"  # noqa: ASYNC240
    assert "+changed" in result.patch
    assert result.exit_code == 0


async def test_nested_repositories_are_skipped_and_reported(
    tmp_repo: Path, fake_docker: FakeDocker, marker: Path
):  # CORE-19
    fake_docker.sandbox_runs(
        "mkdir -p deep/inner && git -C deep/inner init -q && echo secret > deep/inner/f\n"
        "echo kept > deep/keep.txt\n"
        "mkdir plain && echo plain > plain/p.txt\n"
    )
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert "deep/inner" in {p.path for p in result.skipped}
    assert "secret" not in result.patch and "inner" not in result.patch
    assert "b/deep/keep.txt" in result.patch and "b/plain/p.txt" in result.patch


async def test_links_are_recorded_as_links_and_never_read_through(
    tmp_repo: Path, tmp_path: Path, fake_docker: FakeDocker
):  # CORE-19
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP-SECRET-HOST-CONTENT\n")
    fake_docker.sandbox_runs(
        f'ln -s "{outside}/secret.txt" leak.txt\nln -s "{outside}" leakdir\n'
        "ln -s /etc/passwd passwd-link\nln -s ../../.. up\n" + LEGIT
    )
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert "TOP-SECRET-HOST-CONTENT" not in result.patch
    assert "root:" not in result.patch
    assert "new file mode 120000" in result.patch
    assert "+changed" in result.patch


def _snapshot(directory: Path) -> tuple[int, list[str]]:
    return stat.S_IMODE(directory.stat().st_mode), sorted(os.listdir(directory))


LINK_CASES = {
    "git-dir": ('rm -rf .git && ln -s "$OUT" .git', None),
    "git-info": ('rm -rf .git/info && ln -s "$OUT" .git/info', None),
    "home": ('rm -rf .home && ln -s "$OUT" .home', None),
    "intermediate": ('mkdir mid && ln -s "$OUT" mid/sub && echo x > mid/file', None),
}


@pytest.mark.parametrize("case", LINK_CASES, ids=str)
@pytest.mark.parametrize("when", ["before", "during"])
async def test_nothing_outside_is_touched_through_a_link(
    case: str, when: str, tmp_repo: Path, tmp_path: Path, fake_docker: FakeDocker
):  # CORE-19
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel.txt").write_text("keep")
    outside.chmod(0o700)
    before = _snapshot(outside)
    script = LINK_CASES[case][0].replace("$OUT", str(outside))
    if when == "before":
        import subprocess

        subprocess.run(["sh", "-c", script], cwd=tmp_repo, check=True)  # noqa: ASYNC221
        # the caller prepares the checkout as it now is; the link inside is not followed
        prepare_work_dir(tmp_repo)
        fake_docker.sandbox_runs(LEGIT)
    else:
        fake_docker.sandbox_runs(script + "\n" + LEGIT)
    if case == "git-dir" and when == "before":
        # the caller's own `.git` is a link: refused before the attempt, and not followed
        with pytest.raises(SandboxWorkDirError, match="symbolic link"):
            await run_attempt(
                fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
            )
        assert not any(c[0] == "run" for c in fake_docker.calls())
    else:
        result = await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )
        assert "+changed" in result.patch
    assert _snapshot(outside) == before
    assert (outside / "sentinel.txt").read_text() == "keep"


async def test_a_work_directory_that_is_itself_a_link_is_refused(
    tmp_repo: Path, tmp_path: Path, fake_docker: FakeDocker
):  # CORE-19
    link = tmp_path / "linked"
    link.symlink_to(tmp_repo)
    with pytest.raises(SandboxWorkDirError):
        await run_attempt(fake_docker.settings, run_token=TOKEN, repo_dir=link, command=["true"])
    assert not any(c[0] == "run" for c in fake_docker.calls())


async def test_a_fifo_in_the_work_directory_does_not_hang_the_host(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    fake_docker.sandbox_runs("mkfifo pipe; echo ok > file.txt\n")
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert "b/file.txt" in result.patch
    assert "pipe" in {p.path for p in result.skipped}


async def test_oversized_results_are_refused(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(runner, "MAX_PATCH_BYTES", 1000)
    fake_docker.sandbox_runs("head -c 5000 /dev/zero | tr '\\0' a > big.txt\n")
    with pytest.raises(SandboxWorkDirError):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )


async def test_too_many_files_are_refused(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-19
    monkeypatch.setattr(snapshot, "MAX_FILES", 5)
    fake_docker.sandbox_runs("for i in 1 2 3 4 5 6 7 8; do echo $i > f$i; done\n")
    with pytest.raises(SandboxWorkDirError):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )


async def test_odd_file_names_are_data(tmp_repo: Path, fake_docker: FakeDocker, marker: Path):
    fake_docker.sandbox_runs(
        "echo 1 > '-rf'; echo 2 > ':(top)glob*'; printf 3 > \"$(printf 'nl\\nname')\"\n"
        f"echo 4 > '$(touch {marker})'; echo 5 > '--output=pwned'\n"
    )
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert not marker.exists()  # noqa: ASYNC240
    assert not (tmp_repo / "pwned").exists() or (tmp_repo / "pwned").stat().st_size == 0
    assert "glob*" in result.patch and "-rf" in result.patch


EFFECTIVE_AGAINST_PLAIN_GIT = [
    "core.fsmonitor",
    "diff.external",
    "core.hooksPath",
    "filter driver",
    "diff textconv",
    "include.path",
]


@pytest.mark.parametrize("attack", EFFECTIVE_AGAINST_PLAIN_GIT, ids=str)
def test_the_attack_works_against_git_run_the_obvious_way(
    attack: str, tmp_repo: Path, marker: Path
):  # CORE-19
    """Control: without the host-owned git directory these stand-ins do run a host command."""
    import subprocess

    script = _install_evil(marker) + ATTACKS[attack] + LEGIT
    subprocess.run(["sh", "-c", script], cwd=tmp_repo, check=True)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_repo.parent),
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    for args in (["add", "-N", "."], ["add", "-A"], ["diff", "--binary"], ["diff", "--cached"]):
        subprocess.run(["git", *args], cwd=tmp_repo, env=env, capture_output=True)
    assert marker.exists(), f"the stand-in for {attack} did not run on plain git"
