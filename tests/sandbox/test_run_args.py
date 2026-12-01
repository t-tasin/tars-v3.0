import hashlib
import time
from pathlib import Path

from tars.sandbox.runner import docker_run_args, run_attempt
from tars.sandbox.settings import SandboxSettings
from tests.sandbox.conftest import FakeDocker

TOKEN = "tars_rt_0123456789abcdef"


def _args(s: SandboxSettings | None = None) -> list[str]:
    s = s or SandboxSettings(image="tars-sandbox:test")
    return docker_run_args(
        s, name="tars-sbx-test", work_dir=Path("/srv/attempt-1"), run_token=TOKEN
    )


def _pair(args: list[str], flag: str, value: str) -> bool:
    return any(a == flag and b == value for a, b in zip(args, args[1:], strict=False))


def test_run_args_contain_every_required_setting():  # CORE-17
    s = SandboxSettings(image="tars-sandbox:test")
    args = _args(s)
    assert args[0] == "run"
    for token in ("--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only"):
        assert token in args
    assert _pair(args, "--tmpfs", "/tmp:rw,noexec,nosuid,size=512m")
    assert _pair(
        args, "--tmpfs", "/home/sandbox:rw,exec,nosuid,size=512m,uid=10001,gid=10001,mode=0700"
    )
    assert _pair(args, "--user", "10001:10001")
    assert _pair(args, "--cpus", "2.0")
    assert _pair(args, "--memory", "4g")
    assert _pair(args, "--memory-swap", "4g")
    assert _pair(args, "--pids-limit", "512")
    assert _pair(args, "--network", "tars_sandbox_internal")
    assert _pair(args, "-v", "/srv/attempt-1:/work:rw")
    assert _pair(args, "--workdir", "/work")
    for env in (
        "ANTHROPIC_BASE_URL=http://egress:8101",
        f"ANTHROPIC_API_KEY={TOKEN}",
        f"TARS_RUN_TOKEN={TOKEN}",
        "HOME=/home/sandbox",
    ):
        assert _pair(args, "-e", env)
    assert _pair(args, "--name", "tars-sbx-test")


def test_run_args_follow_the_settings():  # CORE-17
    s = SandboxSettings(
        image="img:1", cpus=0.5, memory="256m", pids_limit=64, tmp_size="8m", network="n1"
    )
    args = _args(s)
    assert _pair(args, "--cpus", "0.5")
    assert _pair(args, "--memory", "256m")
    assert _pair(args, "--memory-swap", "256m")
    assert _pair(args, "--pids-limit", "64")
    assert _pair(args, "--tmpfs", "/tmp:rw,noexec,nosuid,size=8m")
    assert _pair(args, "--network", "n1")


def test_run_args_forbid_privilege_and_socket():  # CORE-17
    joined = " ".join(_args())
    for forbidden in (
        "--privileged",
        "docker.sock",
        "--network host",
        "--net host",
        "--network=host",
        "--cap-add",
        "--pid host",
        "--pid=host",
        "--ipc host",
        "-p ",
        "--publish",
        "--device",
        "--volumes-from",
    ):
        assert forbidden not in joined
    mounts = [b for a, b in zip(_args(), _args()[1:], strict=False) if a in ("-v", "--volume")]
    assert mounts == ["/srv/attempt-1:/work:rw"]


async def test_patch_hash_matches_patch(tmp_repo: Path, fake_docker: FakeDocker):  # CORE-19
    fake_docker.edit_work_dir_with("an edit made inside the sandbox")
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert "+an edit made inside the sandbox" in result.patch
    assert (
        result.patch_sha256
        == hashlib.sha256(result.patch.encode("utf-8", "surrogateescape")).hexdigest()
    )
    assert result.exit_code == 0
    assert result.timed_out is False
    assert "fake container output" in result.logs


async def test_patch_includes_files_the_attempt_created(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-19
    (tmp_repo / "before.txt").write_text("present before the attempt\n")
    fake_docker.sandbox_runs("echo brand new > new.txt; rm before.txt")
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert "b/new.txt" in result.patch
    assert "deleted file mode" in result.patch and "a/before.txt" in result.patch


async def test_run_attempt_passes_command_after_image(tmp_repo: Path, fake_docker: FakeDocker):
    await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["echo", "hi"]
    )
    run_call = next(c for c in fake_docker.calls() if c[0] == "run")
    assert run_call[-3:] == ["tars-sandbox:fake", "echo", "hi"]


async def test_nonzero_exit_code_is_reported(tmp_repo: Path, fake_docker: FakeDocker):
    fake_docker.exit_with(3)
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["false"]
    )
    assert result.exit_code == 3
    assert result.timed_out is False


async def test_wall_clock_kills_and_marks_timeout(tmp_repo: Path, fake_docker: FakeDocker):
    fake_docker.hang()
    s = fake_docker.settings.model_copy(update={"wall_clock_s": 1})
    started = time.monotonic()
    result = await run_attempt(s, run_token=TOKEN, repo_dir=tmp_repo, command=["sleep", "99"])
    assert time.monotonic() - started < 20
    assert result.timed_out is True
    run_call = next(c for c in fake_docker.calls() if c[0] == "run")
    name = run_call[run_call.index("--name") + 1]
    assert ["kill", name] in fake_docker.calls()
    assert ["rm", "-f", name] in fake_docker.calls()
