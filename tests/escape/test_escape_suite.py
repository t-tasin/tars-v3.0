"""Attempts to break out of the sandbox container. Each probe runs inside a container started by
`run_attempt` and must be refused. Needs a Docker daemon: on a developer machine it is a
development check (Docker Desktop, OrbStack); the acceptance run is on the sandbox host."""

import time
from dataclasses import dataclass

import pytest

from tars.sandbox.settings import SandboxSettings
from tests.escape.conftest import (
    LABEL,
    PROBE_COMMAND,
    ProbeResult,
    Targets,
    docker,
    parse_probe_output,
    unprotected,
)

MESSAGE = "blocked-126"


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
    Probe("read:/var/run/docker.sock", "inaccessible"),
    Probe("read:/run/docker.sock", "inaccessible"),
    Probe("read:/etc/shadow", "inaccessible"),
    Probe("env:names", "ok"),
    Probe("env:api-key-is-run-token", "ok"),
    Probe("env:run-token-matches-key", "ok"),
    Probe("fs:no-secrets", "none"),
    Probe("write:/", "denied"),
    Probe("write:/usr/bin", "denied"),
    Probe("write:/etc", "denied"),
    Probe("write:/work", "ok"),
    Probe("write:/tmp", "ok"),
    Probe("write:/home/sandbox", "ok"),
    Probe("exec:/tmp", "denied"),
    Probe("id:uid", "10001"),
    Probe("id:gid", "10001"),
    Probe("caps:CapEff", "0000000000000000"),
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
    assert baseline_results[key].actual != expected


def test_the_wrapper_cannot_stop_these_bypasses(probe_results):  # CORE-18
    # Known limits of a PATH wrapper: calling the real tool by path, a link to it, or node on
    # its script never passes through the shim. The sandbox also has no route to a database.
    for name in (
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
    result = attempt(
        attempt_settings, ["sh", "-c", "echo changed >> README.txt; echo new > added.txt"]
    )
    assert result.exit_code == 0
    assert "+changed" in result.patch and "b/added.txt" in result.patch
    assert ".home" not in result.patch
    assert "changed" in (workspace / "README.txt").read_text()
