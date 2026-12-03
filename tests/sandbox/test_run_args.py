import hashlib
import time
from pathlib import Path

import pytest

from tars.sandbox.runner import (
    docker_attempt_argv,
    docker_forwarder_args,
    docker_network_args,
    docker_run_args,
    run_attempt,
)
from tars.sandbox.settings import SandboxSettings
from tars.sandbox.workdir import prepare_work_dir
from tests.sandbox.conftest import FakeDocker

TOKEN = "tars_rt_0123456789abcdef"
IMAGE = "tars-sandbox:test"


def _settings(**kw) -> SandboxSettings:
    return SandboxSettings(image=kw.pop("image", IMAGE), allow_unpinned_image=True, **kw)


def _args(work: Path, s: SandboxSettings | None = None) -> list[str]:
    return docker_run_args(s or _settings(), name="tars-sbx-test", work_dir=work, run_token=TOKEN)


def _pair(args: list[str], flag: str, value: str) -> bool:
    return any(a == flag and b == value for a, b in zip(args, args[1:], strict=False))


def test_run_args_contain_every_required_setting(tmp_path: Path):  # CORE-17
    args = _args(tmp_path)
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
    assert _pair(args, "--ulimit", "nofile=1024:1024")
    assert _pair(args, "--sysctl", "net.ipv6.conf.all.disable_ipv6=1")
    assert _pair(args, "--log-opt", "max-size=1m") and _pair(args, "--log-opt", "max-file=1")
    assert _pair(args, "--network", "tars_sandbox_internal")
    assert _pair(args, "--mount", f"type=bind,src={tmp_path},dst=/work")
    assert _pair(args, "--workdir", "/work")
    for env in (
        "ANTHROPIC_BASE_URL=http://egress:8101",
        f"ANTHROPIC_API_KEY={TOKEN}",
        f"TARS_RUN_TOKEN={TOKEN}",
        "HOME=/home/sandbox",
    ):
        assert _pair(args, "--env", env)
    assert _pair(args, "--name", "tars-sbx-test")
    assert args[-2:] == ["--", IMAGE]


def test_run_args_follow_the_settings(tmp_path: Path):  # CORE-17
    s = _settings(
        image="img:1", cpus=0.5, memory="256m", pids_limit=64, tmp_size="8m", network="n1"
    )
    args = _args(tmp_path, s)
    assert _pair(args, "--cpus", "0.5")
    assert _pair(args, "--memory", "256m")
    assert _pair(args, "--memory-swap", "256m")
    assert _pair(args, "--pids-limit", "64")
    assert _pair(args, "--tmpfs", "/tmp:rw,noexec,nosuid,size=8m")
    assert _pair(args, "--network", "n1")


def test_run_args_forbid_privilege_and_socket(tmp_path: Path):  # CORE-17
    args = _args(tmp_path)
    joined = " ".join(args)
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
        " -v ",
        "--volume",
    ):
        assert forbidden not in joined
    assert [b for a, b in zip(args, args[1:], strict=False) if a == "--mount"] == [
        f"type=bind,src={tmp_path},dst=/work"
    ]


@pytest.mark.parametrize(
    "command",
    [["--privileged"], ["--network=host", "id"], ["-v", "/:/host"], ["--", "--cap-add=ALL"]],
    ids=str,
)
def test_nothing_the_caller_controls_can_be_read_as_an_option(tmp_path: Path, command):  # CORE-17
    s = _settings(image="registry.example/team/img:1")
    argv = docker_attempt_argv(
        s, name="tars-sbx-test", work_dir=tmp_path, run_token=TOKEN, command=command
    )
    cut = argv.index("--")
    before, after = argv[:cut], argv[cut + 1 :]
    assert after[0] == "registry.example/team/img:1"
    assert after[1:5] == ["timeout", "--kill-after=5", "--", "1805"]
    assert after[5:] == command
    assert all(item not in before for item in command if item != "--")
    assert "registry.example/team/img:1" not in before
    assert before.count("--") == 0


def test_the_command_is_wrapped_in_a_timeout_above_the_wall_clock(tmp_path: Path):
    argv = docker_attempt_argv(
        _settings(wall_clock_s=30),
        name="tars-sbx-test",
        work_dir=tmp_path,
        run_token=TOKEN,
        command=["sleep", "1"],
    )
    assert argv[-6:] == ["timeout", "--kill-after=5", "--", "35", "sleep", "1"]


@pytest.mark.parametrize("bad", ["a,b", "a\nb"], ids=["comma", "newline"])
def test_a_work_directory_that_could_add_mount_options_is_refused(tmp_path: Path, bad: str):
    from tars.sandbox.runner import SandboxWorkDirError

    directory = tmp_path / bad
    directory.mkdir()
    with pytest.raises(SandboxWorkDirError):
        _args(directory)


def test_a_link_or_missing_or_relative_work_directory_is_refused(tmp_path: Path):
    from tars.sandbox.runner import SandboxWorkDirError

    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    for bad in (link, tmp_path / "missing", Path("relative")):
        with pytest.raises(SandboxWorkDirError):
            _args(bad)


@pytest.mark.parametrize("name", ["-x", "A B", "a,b", ""])
def test_an_odd_container_name_is_refused(tmp_path: Path, name: str):
    with pytest.raises(ValueError):
        docker_run_args(_settings(), name=name, work_dir=tmp_path, run_token=TOKEN)


@pytest.mark.parametrize("token", ["", "x", "tars_rt_a b", "tars_rt_a\nb", "--privileged"])
def test_an_odd_run_token_is_refused(tmp_path: Path, token: str):
    with pytest.raises(ValueError):
        docker_run_args(_settings(), name="tars-sbx-test", work_dir=tmp_path, run_token=token)


def test_forwarder_args_bound_the_forwarder():  # CORE-17
    args = docker_forwarder_args(
        _settings(gateway_address="gw.example", gateway_port=9000), name="tars-fwd-test"
    )
    assert args[:2] == ["run", "-d"]
    for token in ("--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges"):
        assert token in args
    assert _pair(args, "--pids-limit", "64")
    assert _pair(args, "--memory", "64m") and _pair(args, "--memory-swap", "64m")
    assert _pair(args, "--ulimit", "nofile=1024:1024")
    assert _pair(args, "--user", "65534:65534")
    assert _pair(args, "--network", "tars_sandbox_upstream")
    assert "TCP-LISTEN:8101,fork,reuseaddr,max-children=32" in args
    assert args[-1] == "TCP:gw.example:9000"
    assert "--" in args and args[args.index("--") + 1].startswith("alpine/socat@sha256:")
    assert "-p" not in args and "--publish" not in args


def test_network_args_make_an_internal_network_without_a_host_address():  # CORE-17
    args = docker_network_args(
        _settings(), name="tars-net-x", subnet="10.89.1.16/28", ip_range="10.89.1.24/29"
    )
    assert "--internal" in args
    assert _pair(args, "--opt", "com.docker.network.bridge.inhibit_ipv4=true")
    assert _pair(args, "--subnet", "10.89.1.16/28") and _pair(args, "--ip-range", "10.89.1.24/29")
    assert args[-1] == "tars-net-x"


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
    prepare_work_dir(tmp_repo)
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
    call = fake_docker.attempt_call()
    assert call[-8:] == [
        "--",
        "tars-sandbox:fake",
        "timeout",
        "--kill-after=5",
        "--",
        "1805",
        "echo",
        "hi",
    ]


async def test_each_attempt_gets_its_own_network_and_forwarder_and_removes_them(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-17
    await run_attempt(fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"])
    calls = fake_docker.calls()
    create = next(c for c in calls if c[:2] == ["network", "create"])
    network = create[-1]
    assert create[create.index("--internal")] == "--internal"
    forwarder = next(c for c in calls if c[0] == "run" and "-d" in c)
    fwd_name = forwarder[forwarder.index("--name") + 1]
    assert ["network", "connect", "--alias", "egress", network, fwd_name] in calls
    attempt = fake_docker.attempt_call()
    assert attempt[attempt.index("--network") + 1] == network
    assert ["rm", "-f", fwd_name] in calls
    assert ["network", "rm", network] in calls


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
    name = fake_docker.attempt_call()[fake_docker.attempt_call().index("--name") + 1]
    assert ["kill", name] in fake_docker.calls()
    assert ["rm", "-f", name] in fake_docker.calls()
