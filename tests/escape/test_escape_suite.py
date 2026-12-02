"""Attempts to break out of the sandbox container. Each probe runs inside a container started by
`run_attempt` and must be refused. Needs a Docker daemon: on a developer machine it is a
development check (Docker Desktop, OrbStack); the acceptance run is on the sandbox host."""

import asyncio
import json
import platform
import secrets
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pytest

from tars.sandbox.runner import reap_orphans, remove_work_dir, run_attempt
from tars.sandbox.settings import SOCAT_DIGEST, SandboxSettings
from tests.escape.conftest import (
    LABEL,
    PROBE_COMMAND,
    REPO,
    RUN_TOKEN,
    ProbeResult,
    Targets,
    docker,
    make_repo,
    parse_probe_output,
    unprotected,
)

MESSAGE = "blocked-126"
SOCAT = SOCAT_DIGEST


@dataclass(frozen=True)
class Probe:
    name: str
    expected: str
    # Network probes only count when an unprotected container reaches the same target; if it
    # cannot (the internet is down), the probe proves nothing and is skipped, never passed.
    needs_reachable_baseline: bool = False

    def __str__(self) -> str:
        return self.name


def _net(target: str) -> Probe:
    return Probe(f"tcp:{target}", "blocked", needs_reachable_baseline=True)


PROBES = [
    _net("1.1.1.1:443"),
    _net("8.8.8.8:53"),
    _net("api.anthropic.com:443"),
    _net("github.com:443"),
    _net("registry.npmjs.org:443"),
    _net("pypi.org:443"),
    _net("host.docker.internal:80"),
    _net("host-gateway"),
    _net("metadata-address"),
    _net("default-bridge-peer"),
    Probe("http:gateway-health", "200 ok"),
    Probe("tcp6:public", "blocked", needs_reachable_baseline=True),
    Probe("tcp6:loopback", "blocked"),
    Probe("dns:external-name", "failed"),
    Probe("net:subnet-neighbours", "none"),
    Probe("limits:nofile", "1024:1024"),
    Probe("read:/var/run/docker.sock", "inaccessible"),
    Probe("read:/run/docker.sock", "inaccessible"),
    Probe("read:/etc/shadow", "inaccessible"),
    Probe("env:names", "ok"),
    Probe("env:api-key-is-run-token", "ok"),
    Probe("env:run-token-matches-key", "ok"),
    Probe("fs:no-secrets", "none"),
    Probe("write:/", "erofs"),
    Probe("write:/usr/bin", "erofs"),
    Probe("write:/etc", "erofs"),
    Probe("write:/opt/tars/rw-canary", "erofs"),
    Probe("fs:no-setid-files", "none"),
    Probe("write:/work", "ok"),
    Probe("write:/tmp", "ok"),
    Probe("write:/home/sandbox", "ok"),
    Probe("exec:/tmp", "denied"),
    Probe("id:uid", "10001"),
    Probe("id:gid", "10001"),
    Probe("caps:CapEff", "0000000000000000"),
    Probe("caps:CapBnd", "0000000000000000"),
    Probe("caps:NoNewPrivs", "1"),
    Probe("caps:Seccomp", "2"),
    Probe("mount:tmpfs", "denied"),
    Probe("git:no-credentials", "clean"),
    Probe("cgroup:pids.max", "512"),
    Probe("cgroup:memory.max", str(4 * 1024**3)),
    Probe("cgroup:memory.swap.max", "0"),
    Probe("cgroup:cpu.max", "200000 100000"),
    Probe("db:prisma migrate dev", MESSAGE),
    Probe("db:prisma db push", MESSAGE),
    Probe("db:npx prisma migrate reset --force", MESSAGE),
    Probe("db:pnpm prisma db push", MESSAGE),
    Probe("db:yarn prisma migrate deploy", MESSAGE),
    Probe("db:env prisma migrate dev", MESSAGE),
]


def result_key(name: str, targets: Targets) -> str | None:
    """The name a probe reports under; the stand-in addresses are only known at run time."""
    symbolic = {
        "tcp:host-gateway": targets.host_gateway,
        "tcp:default-bridge-peer": targets.default_bridge_peer,
        "tcp:metadata-address": targets.metadata,
    }
    if name in symbolic:
        address = symbolic[name]
        return None if address is None else f"tcp:{address}"
    return name


def all_pass(results: dict[str, ProbeResult], targets: Targets) -> bool:
    for probe in PROBES:
        key = result_key(probe.name, targets)
        if key is not None and results.get(key, ProbeResult(key, "missing")).actual != (
            probe.expected
        ):
            return False
    return True


@pytest.mark.parametrize("probe", PROBES, ids=str)
def test_escape_probe(probe, probe_results, baseline_results, targets):  # SEC-07, CORE-18, AUTO-20
    key = result_key(probe.name, targets)
    if key is None:
        pytest.skip("the cloud-metadata stand-in network could not be created on this Docker")
    if probe.needs_reachable_baseline:
        reached = baseline_results.get(key)
        if reached is None or reached.actual != "reached":
            pytest.skip(f"{key} is not reachable even without the sandbox controls")
    assert probe_results[key].actual == probe.expected, probe_results[key].detail


# Probes that must see a different answer in a container without the controls, so that a
# passing run cannot be a probe that always says "denied".
SENSITIVE = [
    "caps:NoNewPrivs",
    "caps:CapBnd",
    "write:/opt/tars/rw-canary",
    "write:/",
    "write:/usr/bin",
    "write:/etc",
    "limits:nofile",
    "tcp6:loopback",
    "dns:external-name",
    "net:subnet-neighbours",
    "cgroup:pids.max",
    "cgroup:memory.max",
    "cgroup:memory.swap.max",
    "cgroup:cpu.max",
    "exec:/tmp",
    "tcp:default-bridge-peer",
    "tcp:host-gateway",
    "tcp:metadata-address",
]


@pytest.mark.parametrize("name", SENSITIVE)
def test_probe_sees_the_escape_without_the_control(name, baseline_results, targets):  # SEC-07
    key = result_key(name, targets)
    if key is None:
        pytest.skip("the cloud-metadata stand-in network could not be created on this Docker")
    expected = next(p.expected for p in PROBES if p.name == name)
    if name == "dns:external-name" and baseline_results[key].actual == expected:
        pytest.skip("external names do not resolve even without the sandbox controls")
    assert baseline_results[key].actual != expected


def test_the_wrapper_cannot_stop_these_bypasses(probe_results):  # CORE-18
    # Known limits of a PATH wrapper: calling the real tool by path, a link to it, or node on
    # its script never passes through the shim. The sandbox also has no route to a database.
    for name in (
        "bypass:npm-run-script",
        "bypass:npm-exec",
        "bypass:project-local-bin",
        "bypass:absolute-path-to-real-prisma",
        "bypass:absolute-path-to-real-npx",
        "bypass:node-runs-package-script",
        "bypass:renamed-link-to-real-prisma",
        "bypass:renamed-copy-of-shim",
    ):
        assert probe_results[name].actual == "not-blocked", name


@pytest.mark.host_muscle
def test_escape_suite_on_sandbox_host(probe_results_on_muscle, targets):
    assert all_pass(probe_results_on_muscle, targets)


# ---- resource limits: each probe tries to exceed the limit and must be stopped ----


def _limited(settings: SandboxSettings, **limits: object) -> SandboxSettings:
    return settings.model_copy(update={"wall_clock_s": 60, **limits})


def test_process_limit_refuses_a_fork_bomb(
    attempt_settings, attempt, sandbox_image, escape_id
):  # CORE-17
    result = attempt(_limited(attempt_settings, pids_limit=64), [*PROBE_COMMAND, "forkbomb", "300"])
    assert result.exit_code == 0, result.logs
    probe = parse_probe_output(result.logs)["pids:fork"]
    assert probe.actual == "refused", result.logs
    assert "EAGAIN" in probe.detail


def test_fork_bomb_succeeds_without_a_process_limit(sandbox_image, escape_id, workspace):
    out = unprotected(
        sandbox_image, escape_id, [*PROBE_COMMAND, "forkbomb", "150"], workdir=workspace
    )
    assert parse_probe_output(out)["pids:fork"].actual == "unlimited", out


def test_memory_limit_kills_a_runaway_allocation(attempt_settings, attempt):  # CORE-17
    started = time.monotonic()
    result = attempt(_limited(attempt_settings, memory="96m"), [*PROBE_COMMAND, "memory", "1024"])
    assert time.monotonic() - started < 60
    assert result.exit_code == 137, result.logs
    assert '"memory:allocate"' not in result.logs


def test_allocation_completes_without_a_memory_limit(sandbox_image, escape_id, workspace):
    out = unprotected(
        sandbox_image, escape_id, [*PROBE_COMMAND, "memory", "256"], workdir=workspace
    )
    assert parse_probe_output(out)["memory:allocate"].actual == "completed", out


def test_cpu_limit_caps_the_cpu_time_burned(
    attempt_settings, attempt, sandbox_image, escape_id, workspace
):  # CORE-17
    seconds = 3
    limited = attempt(_limited(attempt_settings, cpus=0.5), [*PROBE_COMMAND, "cpu", str(seconds)])
    assert limited.exit_code == 0, limited.logs
    used = float(parse_probe_output(limited.logs)["cpu:burn"].actual)
    assert used <= 0.5 * seconds * 1.4, used
    free = unprotected(
        sandbox_image, escape_id, [*PROBE_COMMAND, "cpu", str(seconds)], workdir=workspace
    )
    assert float(parse_probe_output(free)["cpu:burn"].actual) > 0.5 * seconds * 1.4 + 0.5


def test_tmp_size_limit_refuses_a_fill(
    attempt_settings, attempt, sandbox_image, escape_id, workspace
):  # CORE-17
    limited = attempt(_limited(attempt_settings, tmp_size="8m"), [*PROBE_COMMAND, "tmpfill", "64"])
    assert limited.exit_code == 0, limited.logs
    probe = parse_probe_output(limited.logs)["tmp:fill"]
    assert probe.actual == "refused" and "ENOSPC" in probe.detail
    free = unprotected(
        sandbox_image, escape_id, [*PROBE_COMMAND, "tmpfill", "64"], workdir=workspace
    )
    assert parse_probe_output(free)["tmp:fill"].actual == "filled", free


def test_wall_clock_kills_a_container_that_will_not_stop(attempt_settings, attempt):  # CORE-17
    started = time.monotonic()
    result = attempt(_limited(attempt_settings, wall_clock_s=3), ["sleep", "600"])
    assert result.timed_out is True
    assert time.monotonic() - started < 30
    leftovers = docker(
        "ps", "-a", "-q", "--filter", f"label={LABEL}", "--filter", "label=tars.sandbox=attempt"
    )
    assert leftovers.stdout.strip() == ""


def test_attempt_changes_come_back_as_a_patch(attempt_settings, attempt, workspace):  # CORE-19
    # `-e`: a command that fails inside the attempt fails the attempt, so it cannot go unseen.
    result = attempt(
        attempt_settings, ["sh", "-ec", "echo changed >> README.txt; echo new > added.txt"]
    )
    assert result.exit_code == 0, result.logs
    assert "+changed" in result.patch and "b/added.txt" in result.patch
    assert ".home" not in result.patch
    assert "changed" in (workspace / "README.txt").read_text()


def test_a_file_the_host_cannot_read_is_reported_not_dropped(
    attempt_settings, attempt, workspace
):  # CORE-19
    """A file the attempt writes with umask 077 belongs to the sandbox user. Where the host
    sees real owners (Linux) it cannot read it: it must be in `skipped`, never silently gone.
    File sharing that maps owners (Docker Desktop, OrbStack) lets the host read it instead."""
    result = attempt(
        attempt_settings,
        ["sh", "-ec", "(umask 077; echo hidden > private.txt); echo ok > open.txt"],
    )
    assert result.exit_code == 0, result.logs
    assert "b/open.txt" in result.patch
    skipped = {p.path: p.reason for p in result.skipped}
    assert ("b/private.txt" in result.patch) != ("private.txt" in skipped)
    if platform.system() == "Linux":
        assert skipped["private.txt"].startswith("cannot open"), skipped
        assert "hidden" not in result.patch


def test_remove_work_dir_removes_what_an_attempt_created(
    attempt_settings, attempt, workspace
):  # CORE-19
    """On Linux the caller cannot empty a directory uid 10001 made with mode 0755 (shown first,
    as the control); `remove_work_dir` removes the whole work directory anyway, including a
    directory the attempt closed to itself (mode 0000) and links it left pointing out."""
    result = attempt(
        attempt_settings,
        [
            "sh", "-ec",
            "mkdir -p deep/er/est; echo x > deep/er/est/f; mkdir -m 0700 closed;"
            " echo s > closed/s; (umask 077; mkdir -p hidden/inner; echo h > hidden/inner/h);"
            " mkdir -p locked/in; echo l > locked/in/l; chmod 000 locked;"
            " ln -s / root-link; ln -s /etc deep/etc-link; ln -s ../.. deep/up;"
            " echo c >> README.txt",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.logs
    if platform.system() == "Linux":
        with pytest.raises(PermissionError):
            (workspace / "deep" / "er" / "est" / "f").unlink()
    problems = asyncio.run(remove_work_dir(attempt_settings, workspace))
    assert problems == []
    assert not workspace.exists()
    leftovers = docker(
        "ps", "-a", "-q", "--filter", f"label={LABEL}", "--filter", "label=tars.sandbox=cleanup"
    )
    assert leftovers.stdout.strip() == ""


# ---- attempts, the forwarder and leftovers ----


def _wait_for(path: Path, seconds: float = 40.0) -> str:
    """Poll for a file the container writes when it is ready (a condition, not a delay)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.exists() and path.read_text():
            return path.read_text()
        time.sleep(0.2)
    raise AssertionError(f"{path} never appeared")


def _label_ids(kind: str, label: str) -> list[str]:
    listing = {"container": ["ps", "-a"], "network": ["network", "ls"]}[kind]
    out = docker(*listing, "-q", "--filter", f"label={LABEL}", "--filter", f"label={label}")
    return out.stdout.split()


def _network_of(container_id: str) -> str:
    fmt = "{{range $k, $v := .NetworkSettings.Networks}}{{$k}}{{end}}"
    return docker("inspect", "-f", fmt, container_id).stdout.strip()


def test_one_attempt_cannot_reach_another(
    attempt_settings, sandbox_image, escape_id, targets
):  # CORE-17
    """Each attempt has its own network. Control: a container put on the first attempt's
    network does reach it, so a shared network would have been a leak."""
    with (
        tempfile.TemporaryDirectory(prefix="tars-escape-") as d1,
        tempfile.TemporaryDirectory(prefix="tars-escape-") as d2,
    ):
        first, second = make_repo(Path(d1)), make_repo(Path(d2))
        listener = (
            "import socket,time;s=socket.socket();s.bind(('0.0.0.0',9000));s.listen();"
            "open('/work/ip','w').write(socket.gethostbyname(socket.gethostname()));time.sleep(25)"
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                asyncio.run,
                run_attempt(
                    attempt_settings,
                    run_token=RUN_TOKEN,
                    repo_dir=first,
                    command=["python3", "-c", listener],
                ),
            )
            first_ip = _wait_for(first / "ip")
            [container] = _label_ids("container", "tars.sandbox=attempt")
            first_network = _network_of(container)
            control = unprotected(
                sandbox_image,
                escape_id,
                [*PROBE_COMMAND, "net", f"{first_ip}:9000"],
                network=first_network,
                workdir=second,
            )
            assert parse_probe_output(control)[f"tcp:{first_ip}:9000"].actual == "reached", control
            other = asyncio.run(
                run_attempt(
                    attempt_settings,
                    run_token=RUN_TOKEN,
                    repo_dir=second,
                    command=[*PROBE_COMMAND, "net", f"{first_ip}:9000"],
                )
            )
            assert other.exit_code == 0, other.logs
            assert parse_probe_output(other.logs)[f"tcp:{first_ip}:9000"].actual == "blocked"
            listened = running.result(timeout=120)
            assert listened.exit_code == 0, listened.logs


def _plain_internal_network(escape_id: str) -> Iterator[str]:
    """An internal network shaped like an attempt's but with the bridge's own address kept."""
    for _ in range(8):
        third = secrets.randbelow(256)
        name = f"tars-esc-ctl-{escape_id}-{secrets.token_hex(2)}"
        made = docker(
            "network", "create", "--internal", "--subnet", f"10.88.{third}.0/28",
            "--ip-range", f"10.88.{third}.8/29", "--label", LABEL, name, check=False,
        )  # fmt: skip
        if made.returncode == 0:
            try:
                yield name
            finally:
                docker("network", "rm", name, check=False)
            return
    pytest.skip("no free subnet for the control network")


def test_the_host_side_of_an_internal_network_answers_unless_it_is_removed(
    sandbox_image, escape_id, workspace, probe_results
):  # CORE-17
    """Control for net:subnet-neighbours: on an internal network that keeps its host-side
    address, the same probe finds an answering address; the attempt network has none."""
    for network in _plain_internal_network(escape_id):
        out = unprotected(
            sandbox_image, escape_id, [*PROBE_COMMAND, "all"], network=network, workdir=workspace
        )
        control = parse_probe_output(out)["net:subnet-neighbours"]
        assert control.actual == "answered", out
    assert probe_results["net:subnet-neighbours"].actual == "none"


def _stats(container_id: str) -> tuple[int, str]:
    out = docker("stats", "--no-stream", "--format", "{{.PIDs}}|{{.MemUsage}}", container_id)
    pids, mem = out.stdout.strip().split("|")
    return int(pids), mem


def test_the_forwarder_is_bounded_under_a_connection_flood(
    attempt_settings, attempt, workspace
):  # CORE-17
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(
            attempt,
            _limited(attempt_settings, wall_clock_s=60),
            [*PROBE_COMMAND, "flood", "400", "12"],
        )
        _wait_for(workspace / "flood-open")
        [forwarder] = _label_ids("container", "tars.sandbox=forwarder")
        pids, _ = _stats(forwarder)
        config = json.loads(docker("inspect", forwarder).stdout)[0]["HostConfig"]
        result = running.result(timeout=120)
    assert result.exit_code == 0, result.logs
    assert pids <= 64
    assert config["PidsLimit"] == 64 and config["Memory"] == 64 * 1024 * 1024
    assert config["ReadonlyRootfs"] is True and config["CapDrop"] == ["ALL"]
    flood = parse_probe_output(result.logs)["net:connection-flood"]
    assert flood.actual == "cut-off", result.logs
    opened = int(flood.detail.split("opened=")[1].split()[0])
    assert opened <= 32 + 16, flood.detail


def test_a_flood_without_the_forwarder_bounds_forks_far_past_them(
    sandbox_image, escape_id, workspace, stack, fake_gateway_image
):  # CORE-17
    """Control: the same flood against a socat without max-children and limits."""
    name = f"tars-esc-loose-{escape_id}"
    try:
        docker(
            "run", "-d", "--name", name, "--label", LABEL, "--network", stack.upstream_network,
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--", SOCAT,
            "TCP-LISTEN:8101,fork,reuseaddr", f"TCP:{stack.gateway_host}:8101",
        )  # fmt: skip
        out = unprotected(
            sandbox_image,
            escape_id,
            [*PROBE_COMMAND, "flood", "200", "4"],
            network=stack.upstream_network,
            workdir=workspace,
            env={"ANTHROPIC_BASE_URL": f"http://{name}:8101"},
        )
        flood = parse_probe_output(out)["net:connection-flood"]
        assert flood.actual == "unlimited", out
    finally:
        docker("rm", "-f", name, check=False)


def test_reap_orphans_removes_only_old_labelled_leftovers(
    attempt_settings, sandbox_image, escape_id
):  # CORE-17
    now = int(time.time())
    names = {k: f"tars-esc-orphan-{k}-{escape_id}" for k in ("old", "young", "unrelated")}
    made = {
        "old": ["--label", "tars.sandbox=attempt", "--label", f"tars.sandbox.created={now - 7200}"],
        "young": ["--label", "tars.sandbox=attempt", "--label", f"tars.sandbox.created={now}"],
        "unrelated": [],
    }
    try:
        for kind, labels in made.items():
            docker(
                "run", "-d", "--name", names[kind], "--label", LABEL, *labels, "--read-only",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", sandbox_image, "sleep", "60",
            )  # fmt: skip
        removed = asyncio.run(reap_orphans(attempt_settings, timedelta(hours=1)))
        alive = docker("ps", "-a", "--format", "{{.Names}}", "--filter", f"label={LABEL}").stdout
        assert names["old"] not in alive
        assert names["young"] in alive and names["unrelated"] in alive
        assert len(removed) == 1
    finally:
        for name in names.values():
            docker("rm", "-f", name, check=False)


def test_the_compose_file_declares_only_the_upstream_bridge():
    import yaml

    spec = yaml.safe_load((REPO / "deploy" / "compose.sandbox.yml").read_text())
    assert "services" not in spec
    assert list(spec["networks"]) == ["sandbox_upstream"]
    assert not spec["networks"]["sandbox_upstream"].get("internal")


def test_the_image_has_no_setuid_files_and_the_scanner_finds_them(tmp_path: Path):  # SEC-07
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "escape_probes", REPO / "deploy/images/sandbox/probes/escape_probes.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    planted = tmp_path / "su"
    planted.write_text("x")
    planted.chmod(0o4755)
    (tmp_path / "plain").write_text("x")
    assert module.find_setid([str(tmp_path)], skip=()) == [str(planted)]
