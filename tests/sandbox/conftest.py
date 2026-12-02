import os
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from tars.sandbox.settings import SandboxSettings
from tars.sandbox.workdir import prepare_work_dir

# A stand-in for the docker client. `version` reports a Docker Engine (or what a test sets).
# `run` records its arguments, optionally appends a line to
# the file `fake_edit` in the mounted work directory, then either exits with the status in
# `fake_exit` or (when `fake_hang` exists) stays alive until killed. `kill` and `rm` are
# recorded so a test can see the runner end the container.
FAKE_DOCKER = """#!/bin/sh
state="$(dirname "$0")"
sub="$1"
echo "$@" >> "$state/calls.log"
case "$sub" in
  run)
    for a in "$@"; do
      case "$a" in
        -d) exit 0 ;;
        type=bind,src=*,dst=/work|type=bind,src=*,dst=/work,*)
          work="${a#type=bind,src=}"; work="${work%%,dst=/work*}" ;;
      esac
    done
    if [ -f "$state/fake_edit" ]; then cat "$state/fake_edit" >> "$work/README.txt"; fi
    # what hostile code in the container could do to the work directory
    if [ -f "$state/fake_sh" ]; then (cd "$work" && . "$state/fake_sh"); fi
    echo "fake container output"
    if [ -f "$state/fake_hang" ]; then
      echo $$ > "$state/hanging"
      exec sleep 60
    fi
    exit "$(cat "$state/fake_exit" 2>/dev/null || echo 0)"
    ;;
  kill)
    if [ -f "$state/fake_ignore_kill" ]; then exit 0; fi
    if [ -f "$state/hanging" ]; then kill "$(cat "$state/hanging")"; fi
    exit 0
    ;;
  rm)
    if [ -f "$state/fake_rm_fail" ]; then echo "Error: cannot remove"; exit 1; fi
    if [ -f "$state/fake_rm_missing" ]; then echo "Error: No such container: x"; exit 1; fi
    exit 0
    ;;
  ps) cat "$state/list_ps" 2>/dev/null; exit 0 ;;
  version)
    if [ -f "$state/fake_version_fails" ]; then echo "Cannot connect to the daemon"; exit 1; fi
    if [ -f "$state/fake_version" ]; then cat "$state/fake_version"; else
      echo '{"Version":"29.4.2","Components":[{"Name":"Engine","Version":"29.4.2"}]}'
    fi
    exit 0
    ;;
  network|volume)
    if [ "$2" = ls ]; then cat "$state/list_$sub" 2>/dev/null; fi
    exit 0
    ;;
  *) exit 0 ;;
esac
"""


class FakeDocker:
    def __init__(self, directory: Path) -> None:
        self.dir = directory
        script = directory / "docker"
        script.write_text(FAKE_DOCKER)
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        self.settings = SandboxSettings(
            image="tars-sandbox:fake", docker_bin=str(script), allow_unpinned_image=True
        )

    def attempt_call(self) -> list[str]:
        """The `docker run` of the attempt container (the forwarder's run is detached)."""
        return next(c for c in self.calls() if c[0] == "run" and "-d" not in c)

    def calls(self) -> list[list[str]]:
        log = self.dir / "calls.log"
        return [line.split() for line in log.read_text().splitlines()] if log.exists() else []

    def edit_work_dir_with(self, line: str) -> None:
        (self.dir / "fake_edit").write_text(line + "\n")

    def sandbox_runs(self, script: str) -> None:
        """Shell run inside the work directory while the 'container' is running."""
        (self.dir / "fake_sh").write_text(script)

    def listing(self, kind: str, text: str) -> None:
        """What `docker ps -a` (kind "ps"), `network ls` ("network") or `volume ls` ("volume")
        prints."""
        (self.dir / f"list_{kind}").write_text(text)

    def removals_fail(self) -> None:
        (self.dir / "fake_rm_fail").write_text("")

    def removals_find_nothing(self) -> None:
        (self.dir / "fake_rm_missing").write_text("")

    def ignore_kill(self) -> None:
        """`docker kill` succeeds but the container client keeps running."""
        (self.dir / "fake_ignore_kill").write_text("")

    def reports_version(self, text: str) -> None:
        """What `docker version --format '{{json .Server}}'` prints (default: Docker Engine
        29.4.2)."""
        (self.dir / "fake_version").write_text(text + "\n")

    def version_fails(self) -> None:
        (self.dir / "fake_version_fails").write_text("")

    def hang(self) -> None:
        (self.dir / "fake_hang").write_text("")

    def exit_with(self, code: int) -> None:
        (self.dir / "fake_exit").write_text(str(code))


@pytest.fixture
def fake_docker(tmp_path: Path) -> FakeDocker:
    directory = tmp_path / "fakebin"
    directory.mkdir()
    return FakeDocker(directory)


@pytest.fixture
def tmp_repo(tmp_path: Path) -> Iterator[Path]:
    """A small git repository with one committed file, prepared for the sandbox user (pytest's
    `tmp_path` is mode 0700, as `prepare_work_dir` requires of the parent)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for args in (
        ["init", "-q", "-b", "main"],
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "t"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, env=env)
    (repo / "README.txt").write_text("hello\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True, env=env)
    assert prepare_work_dir(repo) == []
    yield repo
