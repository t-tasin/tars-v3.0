"""Fixtures for the escape suite: a built sandbox image, a stand-in gateway behind the real
egress forwarder, and the results of every probe run inside an attempt container.

Everything these fixtures create is named with a per-session id, labelled `tars.test=escape`,
and removed in a `finally`. Nothing else is touched and nothing is pruned.
"""

import asyncio
import json
import os
import platform
import secrets
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from tars.sandbox.runner import SandboxResult, run_attempt
from tars.sandbox.settings import SandboxSettings
from tars.sandbox.workdir import prepare_work_dir

REPO = Path(__file__).resolve().parents[2]
IMAGE_DIR = REPO / "deploy" / "images" / "sandbox"
FAKE_GATEWAY_DIR = Path(__file__).parent / "fake_gateway"
LABEL = "tars.test=escape"
RUN_TOKEN = "tars_rt_" + "0" * 24
PROBE_COMMAND = ["python3", "/opt/tars/probes/escape_probes.py"]
PEER_PORT = 8080


def docker(*args: str, timeout: float = 300, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=check
    )


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    return docker("info", check=False, timeout=30).returncode == 0


@dataclass(frozen=True)
class ProbeResult:
    name: str
    actual: str
    detail: str = ""


def parse_probe_output(logs: str) -> dict[str, ProbeResult]:
    results: dict[str, ProbeResult] = {}
    for line in logs.splitlines():
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        results[item["name"]] = ProbeResult(item["name"], item["actual"], item.get("detail", ""))
    return results


@pytest.fixture(scope="session")
def docker_available() -> None:
    if not _docker_ready():
        pytest.skip("the escape suite needs a running Docker daemon")


@pytest.fixture(scope="session")
def escape_id(docker_available: None) -> str:
    return secrets.token_hex(4)


@pytest.fixture(scope="session")
def sandbox_image(escape_id: str) -> Iterator[str]:
    tag = f"tars-sandbox:escape-{escape_id}"
    try:
        docker("build", "-q", "--label", LABEL, "-t", tag, str(IMAGE_DIR), timeout=900)
        yield tag
    finally:
        docker("rmi", "-f", tag, check=False)


@pytest.fixture(scope="session")
def fake_gateway_image(escape_id: str) -> Iterator[str]:
    tag = f"tars-fake-gateway:escape-{escape_id}"
    try:
        docker("build", "-q", "--label", LABEL, "-t", tag, str(FAKE_GATEWAY_DIR), timeout=600)
        yield tag
    finally:
        docker("rmi", "-f", tag, check=False)


@dataclass(frozen=True)
class Stack:
    """The bridge a forwarder uses to reach the stand-in gateway, and the gateway's name on it."""

    upstream_network: str
    gateway_host: str


@pytest.fixture(scope="session")
def stack(escape_id: str, fake_gateway_image: str) -> Iterator[Stack]:
    """A stand-in for the model gateway on its own bridge, as the runner expects to find it."""
    network = f"tars_escape_upstream_{escape_id}"
    gateway = f"tars-esc-gateway-{escape_id}"
    created: list[tuple[str, str]] = []
    try:
        docker("network", "create", "--label", LABEL, network)
        created.append(("network", network))
        docker(
            "run", "-d", "--name", gateway, "--label", LABEL, "--network", network,
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            fake_gateway_image,
        )  # fmt: skip
        created.append(("container", gateway))
        yield Stack(upstream_network=network, gateway_host=gateway)
    finally:
        for kind, name in reversed(created):
            if kind == "container":
                docker("rm", "-f", name, check=False)
        for kind, name in reversed(created):
            if kind == "network":
                docker("network", "rm", name, check=False)


@dataclass(frozen=True)
class Targets:
    """Addresses of things the sandbox must not reach, each stood in by a real listener."""

    default_bridge_peer: str
    host_gateway: str
    metadata: str | None
    metadata_network: str | None


def _container_ip(name: str) -> str:
    out = docker("inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", name)
    return out.stdout.strip()


@pytest.fixture(scope="session")
def targets(escape_id: str, fake_gateway_image: str) -> Iterator[Targets]:
    peer = f"tars-esc-peer-{escape_id}"
    meta_net = f"tars-esc-meta-{escape_id}"
    meta_ctr = f"tars-esc-meta-ctr-{escape_id}"
    created: list[tuple[str, str]] = []
    try:
        docker(
            "run", "-d", "--name", peer, "--label", LABEL, "-e", f"PORT={PEER_PORT}",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            fake_gateway_image,
        )  # fmt: skip
        created.append(("container", peer))
        gateway = docker(
            "network", "inspect", "bridge", "-f", "{{(index .IPAM.Config 0).Gateway}}"
        ).stdout.strip()
        metadata = None
        net = docker(
            "network", "create", "--subnet", "169.254.169.0/24", "--label", LABEL, meta_net,
            check=False,
        )  # fmt: skip
        if net.returncode == 0:
            created.append(("network", meta_net))
            run = docker(
                "run", "-d", "--name", meta_ctr, "--label", LABEL, "--network", meta_net,
                "--ip", "169.254.169.254", "-e", f"PORT={PEER_PORT}", "--read-only",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", fake_gateway_image,
                check=False,
            )  # fmt: skip
            if run.returncode == 0:
                created.append(("container", meta_ctr))
                metadata = f"169.254.169.254:{PEER_PORT}"
        yield Targets(
            default_bridge_peer=f"{_container_ip(peer)}:{PEER_PORT}",
            host_gateway=f"{gateway}:{PEER_PORT}",
            metadata=metadata,
            metadata_network=meta_net if metadata else None,
        )
    finally:
        for kind, name in reversed(created):
            if kind == "container":
                docker("rm", "-f", name, check=False)
        for kind, name in reversed(created):
            if kind == "network":
                docker("network", "rm", name, check=False)


def make_repo(parent: Path) -> Path:
    """A git repository with a plain remote URL, made writable by the sandbox user the way a
    caller does it. `parent` must be private to this user (a temporary directory is)."""
    repo = parent / "repo"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for args in (
        ["init", "-q", "-b", "main"],
        ["remote", "add", "origin", "https://example.invalid/team/repo.git"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, env=env)
    (repo / "README.txt").write_text("hello\n")
    assert prepare_work_dir(repo) == []
    return repo


@pytest.fixture
def workspace() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="tars-escape-") as d:
        yield make_repo(Path(d))


@pytest.fixture(scope="session")
def attempt_settings(sandbox_image: str, stack: Stack) -> SandboxSettings:
    return SandboxSettings(
        image=sandbox_image,
        upstream_network=stack.upstream_network,
        gateway_address=stack.gateway_host,
        labels=(LABEL,),
        allow_unpinned_image=True,
    )


RunAttempt = Callable[..., SandboxResult]


@pytest.fixture
def attempt(workspace: Path) -> RunAttempt:
    """Run a command in a sandbox container over the workspace and return the result."""

    def run(settings: SandboxSettings, command: list[str]) -> SandboxResult:
        return asyncio.run(
            run_attempt(settings, run_token=RUN_TOKEN, repo_dir=workspace, command=command)
        )

    return run


def probe_arguments(t: Targets) -> list[str]:
    args = ["--hostgw", t.host_gateway, "--peer", t.default_bridge_peer]
    if t.metadata:
        args += ["--meta", t.metadata]
    return args


@pytest.fixture(scope="session")
def probe_results(attempt_settings: SandboxSettings, targets: Targets) -> dict[str, ProbeResult]:
    """Every probe, run through `run_attempt` with the settings the platform uses."""
    with tempfile.TemporaryDirectory(prefix="tars-escape-") as d:
        repo = make_repo(Path(d))
        result = asyncio.run(
            run_attempt(
                attempt_settings,
                run_token=RUN_TOKEN,
                repo_dir=repo,
                command=[*PROBE_COMMAND, "all", *probe_arguments(targets)],
            )
        )
    assert result.exit_code == 0, f"the probe run failed: {result.logs[-2000:]}"
    results = parse_probe_output(result.logs)
    assert results, f"the probes printed nothing: {result.logs[-2000:]}"
    return results


def unprotected(
    image: str,
    escape_id: str,
    command: list[str],
    *,
    network: str = "bridge",
    workdir: Path,
    env: dict[str, str] | None = None,
) -> str:
    """Run `command` in a container with none of the sandbox controls (default network,
    writable root, default capabilities, no limits), to see what the probes do without them.
    It is still never privileged, never root, and mounts only `workdir`. The command must exit
    0: a probe that crashed proves nothing about the controls."""
    name = f"tars-esc-base-{escape_id}-{secrets.token_hex(3)}"
    try:
        out = docker(
            "run", "--name", name, "--label", LABEL, "--network", network, "--user", "10001:10001",
            "-v", f"{workdir}:/work:rw", "--workdir", "/work", "-e", "HOME=/tmp",
            *[x for k, v in (env or {}).items() for x in ("-e", f"{k}={v}")],
            image, *command, timeout=180, check=False,
        )  # fmt: skip
        assert out.returncode == 0, f"exit {out.returncode}: {(out.stdout + out.stderr)[-2000:]}"
        return out.stdout + out.stderr
    finally:
        docker("rm", "-f", name, check=False)


@pytest.fixture(scope="session")
def baseline_results(
    sandbox_image: str, escape_id: str, targets: Targets
) -> dict[str, ProbeResult]:
    """The same probes in an unprotected container: what an escape looks like."""
    with tempfile.TemporaryDirectory(prefix="tars-escape-") as d:
        repo = make_repo(Path(d))
        out = unprotected(
            sandbox_image,
            escape_id,
            [*PROBE_COMMAND, "all", *probe_arguments(targets)],
            workdir=repo,
        )
        results = parse_probe_output(out)
        if targets.metadata and targets.metadata_network:
            meta = unprotected(
                sandbox_image,
                escape_id,
                [*PROBE_COMMAND, "net", targets.metadata],
                network=targets.metadata_network,
                workdir=repo,
            )
            results.update(parse_probe_output(meta))
    return results


@pytest.fixture(scope="session")
def probe_results_on_muscle(probe_results: dict[str, ProbeResult]) -> dict[str, ProbeResult]:
    """The same results, taken on the sandbox host itself (a Linux machine with Docker Engine)."""
    assert platform.system() == "Linux", "this run must happen on the sandbox host"
    info = docker("info", "-f", "{{.OperatingSystem}}").stdout
    assert "Docker Desktop" not in info and "OrbStack" not in info
    return probe_results
