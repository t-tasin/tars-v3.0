"""Start one locked-down container per attempt and collect what it changed."""

import asyncio
import functools
import hashlib
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from tars.sandbox.settings import SandboxSettings
from tars.sandbox.snapshot import (
    IgnoreRules,
    SandboxWorkDirError,
    SkippedPath,
    snapshot,
)

__all__ = [
    "SandboxEnvironmentError",
    "SandboxResult",
    "SandboxWorkDirError",
    "SkippedPath",
    "docker_forwarder_args",
    "docker_run_args",
    "reap_orphans",
    "run_attempt",
]

SANDBOX_UID = 10001
MAX_LOG_BYTES = 1024 * 1024
MAX_PATCH_BYTES = 64 * 1024 * 1024
MIN_GIT = (2, 32)
# Every git invocation on the host is killed (with its process group) after this long.
GIT_TIMEOUT_S = 60
# The container's home is its own memory-backed directory, not a path in the work directory,
# so the host never creates or changes anything inside the directory the attempt controls.
HOME_PATH = "/home/sandbox"
# Bounds on the attempt container beyond CPU, memory and processes.
NOFILE_LIMIT = 1024
LOG_MAX_SIZE = "1m"
# The container's own `timeout` fires this long after the wall clock, as a second line.
WALL_CLOCK_GRACE_S = 5
# Bounds on the per-attempt forwarder.
FORWARDER_MAX_CHILDREN = 32
FORWARDER_PIDS = 64
FORWARDER_MEMORY = "64m"
FORWARDER_CPUS = "0.5"
FORWARDER_USER = "65534:65534"
SUBNET_ATTEMPTS = 8
READY_POLLS = 40

LABEL_KIND = "tars.sandbox"
LABEL_CREATED = "tars.sandbox.created"
ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
TOKEN_RE = re.compile(r"^tars_rt_[A-Za-z0-9_-]{1,128}$")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,62}$")
GIT_CONFIG_FLAGS = [
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "core.symlinks=true",
    "-c", "core.attributesFile=/dev/null",
    "-c", "core.excludesFile=/dev/null",
    "-c", "protocol.allow=never",
    "-c", "submodule.recurse=false",
    "-c", "diff.ignoreSubmodules=all",
]  # fmt: skip
GIT_DIFF_FLAGS = [
    "--binary", "--no-color", "--no-renames",
    "--no-ext-diff", "--no-textconv", "--ignore-submodules=all",
]  # fmt: skip


class SandboxEnvironmentError(Exception):
    """The host cannot run an attempt safely (git too old, network or forwarder not created)."""


@dataclass(frozen=True)
class SandboxResult:
    patch: str
    patch_sha256: str
    logs: str
    exit_code: int
    timed_out: bool
    # Paths left out of the patch and why: nested repositories, special files, unreadable entries.
    skipped: tuple[SkippedPath, ...] = ()


def _labels(s: SandboxSettings, kind: str, created: int) -> list[str]:
    args: list[str] = []
    for label in (f"{LABEL_KIND}={kind}", f"{LABEL_CREATED}={created}", *s.labels):
        args += ["--label", label]
    return args


def _checked_mount_source(work_dir: Path) -> str:
    text = str(work_dir)
    if not work_dir.is_absolute() or "," in text or any(ord(c) < 32 for c in text):
        raise SandboxWorkDirError("work directory path is not a plain absolute path")
    if work_dir.is_symlink() or not work_dir.is_dir():
        raise SandboxWorkDirError("work directory is not a real directory")
    return text


def docker_run_args(s: SandboxSettings, *, name: str, work_dir: Path, run_token: str) -> list[str]:
    """The arguments after `docker` that start the attempt container, ending with `--` and the
    image; the command goes after that, so nothing the caller passes can be read as an option.

    The container has no capabilities, no privilege escalation, a read-only root, one writable
    work directory, bounded CPU, memory, processes and open files, no IPv6, and a route only to
    the internal network that holds this attempt's egress forwarder."""
    if not NAME_RE.match(name):
        raise ValueError("the container name is not a plain name")
    if not TOKEN_RE.match(run_token):
        raise ValueError("the run token is not a tars_rt_ token")
    source = _checked_mount_source(work_dir)
    args = [
        "run",
        "--name", name,
        "--pull=never",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs", f"/tmp:rw,noexec,nosuid,size={s.tmp_size}",
        "--tmpfs",
        f"{HOME_PATH}:rw,exec,nosuid,size={s.tmp_size},uid={SANDBOX_UID},gid={SANDBOX_UID},mode=0700",
        "--user", f"{SANDBOX_UID}:{SANDBOX_UID}",
        "--cpus", str(s.cpus),
        "--memory", s.memory,
        "--memory-swap", s.memory,
        "--pids-limit", str(s.pids_limit),
        "--ulimit", f"nofile={NOFILE_LIMIT}:{NOFILE_LIMIT}",
        "--sysctl", "net.ipv6.conf.all.disable_ipv6=1",
        "--sysctl", "net.ipv6.conf.default.disable_ipv6=1",
        "--log-driver", "json-file",
        "--log-opt", f"max-size={LOG_MAX_SIZE}",
        "--log-opt", "max-file=1",
        "--network", s.network,
        "--mount", f"type=bind,src={source},dst=/work",
        "--workdir", "/work",
    ]  # fmt: skip
    created = int(time.time())
    args += _labels(s, "attempt", created)
    env = {
        "ANTHROPIC_BASE_URL": f"http://{s.egress_host}:{s.egress_port}",
        "ANTHROPIC_API_KEY": run_token,
        "TARS_RUN_TOKEN": run_token,
        "HOME": HOME_PATH,
    }
    for key, value in env.items():
        if not ENV_KEY_RE.match(key):
            raise ValueError("an environment variable name is not plain")
        args += ["--env", f"{key}={value}"]
    return [*args, "--", s.image]


def docker_attempt_argv(
    s: SandboxSettings, *, name: str, work_dir: Path, run_token: str, command: list[str]
) -> list[str]:
    """`docker_run_args` plus the command, wrapped in `timeout` as a second wall-clock line."""
    wrapped = [
        "timeout",
        f"--kill-after={WALL_CLOCK_GRACE_S}",
        "--",
        str(s.wall_clock_s + WALL_CLOCK_GRACE_S),
        *command,
    ]
    return [*docker_run_args(s, name=name, work_dir=work_dir, run_token=run_token), *wrapped]


def docker_forwarder_args(s: SandboxSettings, *, name: str) -> list[str]:
    """The arguments after `docker` for one attempt's egress forwarder: a socat that passes one
    TCP port to the gateway and nothing else, with bounded connections, processes, memory and
    files, a read-only root, no capabilities and a non-root user. It starts on the upstream
    network; the runner then connects it to the attempt's internal network as `egress`."""
    if not NAME_RE.match(name):
        raise ValueError("the container name is not a plain name")
    created = int(time.time())
    return [
        "run", "-d",
        "--name", name,
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user", FORWARDER_USER,
        "--pids-limit", str(FORWARDER_PIDS),
        "--memory", FORWARDER_MEMORY,
        "--memory-swap", FORWARDER_MEMORY,
        "--cpus", FORWARDER_CPUS,
        "--ulimit", f"nofile={NOFILE_LIMIT}:{NOFILE_LIMIT}",
        "--log-driver", "json-file",
        "--log-opt", f"max-size={LOG_MAX_SIZE}",
        "--log-opt", "max-file=1",
        "--network", s.upstream_network,
        *_labels(s, "forwarder", created),
        "--", s.forwarder_image,
        f"TCP-LISTEN:{s.egress_port},fork,reuseaddr,max-children={FORWARDER_MAX_CHILDREN}",
        f"TCP:{s.gateway_address}:{s.gateway_port}",
    ]  # fmt: skip


def docker_network_args(s: SandboxSettings, *, name: str, subnet: str, ip_range: str) -> list[str]:
    """An internal bridge network with no route out, no IPv6, and no address on the host side:
    the subnet's first address (the bridge's usual gateway) is left unassigned, so nothing on
    the host answers inside it."""
    return [
        "network", "create",
        "--driver", "bridge",
        "--internal",
        "--subnet", subnet,
        "--ip-range", ip_range,
        "--opt", "com.docker.network.bridge.inhibit_ipv4=true",
        *_labels(s, "network", int(time.time())),
        name,
    ]  # fmt: skip


def _random_subnet(s: SandboxSettings) -> tuple[str, str]:
    """A random /28 in the pool, and the upper half of it (so the first address stays free)."""
    a, b = s.subnet_pool.split(".")[:2]
    third = secrets.randbelow(256)
    fourth = 16 * secrets.randbelow(16)
    return f"{a}.{b}.{third}.{fourth}/28", f"{a}.{b}.{third}.{fourth + 8}/29"


async def _drain(stream: asyncio.StreamReader, sink: bytearray) -> None:
    """Read to the end, keeping at most MAX_LOG_BYTES so a chatty container cannot fill memory."""
    while chunk := await stream.read(65536):
        room = MAX_LOG_BYTES - len(sink)
        if room > 0:
            sink += chunk[:room]


async def _docker(s: SandboxSettings, *args: str, limit_s: float = 60) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        s.docker_bin,
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), limit_s)
    except TimeoutError:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        return 124, "docker call timed out"
    return int(proc.returncode or 0), out[:4096].decode(errors="replace")


@functools.lru_cache(maxsize=1)
def check_git_version() -> tuple[int, ...]:
    """The host's git version; refuses a git older than MIN_GIT (it must honour
    GIT_CONFIG_GLOBAL and GIT_CONFIG_SYSTEM and diff trees without a work tree)."""
    git = shutil.which("git")
    if git is None:
        raise SandboxEnvironmentError("git is not installed on the host")
    out = subprocess.run([git, "--version"], capture_output=True, text=True, timeout=10).stdout
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", out)
    if not m:
        raise SandboxEnvironmentError("cannot read the host's git version")
    version = tuple(int(x) for x in m.groups() if x is not None)
    if version[:2] < MIN_GIT:
        raise SandboxEnvironmentError(f"git {MIN_GIT[0]}.{MIN_GIT[1]} or newer is required")
    return version


class _HostGit:
    """Git on the host, over an object store the host owns, and never over the work directory.

    Only two commands run: `init --bare` and `diff` of two tree ids. No work tree, no index and
    no repository configuration from the attempt are involved; configuration from the user and
    the system is switched off; the environment holds a minimal PATH and an empty home. Each
    call has a hard timeout (the process group is killed) and a bounded output."""

    def __init__(self, state: Path) -> None:
        self.git = shutil.which("git") or "git"
        self.state = state
        self.git_dir = state / "gitdir"
        self.objects = self.git_dir / "objects"
        (state / "home").mkdir()
        self.env = {
            "PATH": f"{Path(self.git).parent}:/usr/bin:/bin",
            "HOME": str(state / "home"),
            "GIT_DIR": str(self.git_dir),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        }

    async def run(self, *args: str, cap: int = 1 << 20) -> bytes:
        env = dict(self.env)
        if args[0] == "init":
            del env["GIT_DIR"]
        proc = await asyncio.create_subprocess_exec(
            self.git,
            *GIT_CONFIG_FLAGS,
            *args,
            cwd=self.state,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        assert proc.stdout is not None
        sink = bytearray()

        async def read() -> None:
            while chunk := await proc.stdout.read(65536):  # type: ignore[union-attr]
                sink.extend(chunk)
                if len(sink) > cap:
                    raise SandboxWorkDirError("the patch is larger than the limit")
            await proc.wait()

        try:
            await asyncio.wait_for(read(), GIT_TIMEOUT_S)
        except TimeoutError as e:
            raise SandboxWorkDirError(f"git {args[0]} timed out") from e
        finally:
            if proc.returncode is None:
                with suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        if proc.returncode != 0:
            raise SandboxWorkDirError(f"git {args[0]} failed")
        return bytes(sink)

    async def prepare(self) -> None:
        await self.run(
            "init", "--bare", "--quiet", "--object-format=sha1", "--template=", str(self.git_dir)
        )

    async def diff(self, old: str, new: str) -> bytes:
        return await self.run("diff", *GIT_DIFF_FLAGS, old, new, cap=MAX_PATCH_BYTES)


async def _wait_ready(s: SandboxSettings, forwarder: str) -> None:
    for _ in range(READY_POLLS):
        code, _ = await _docker(
            s, "exec", forwarder, "nc", "-z", "127.0.0.1", str(s.egress_port), limit_s=10
        )
        if code == 0:
            return
        await asyncio.sleep(0.25)
    raise SandboxEnvironmentError("the egress forwarder did not start")


async def _create_network(s: SandboxSettings, name: str) -> None:
    last = ""
    for _ in range(SUBNET_ATTEMPTS):
        subnet, ip_range = _random_subnet(s)
        code, last = await _docker(
            s, *docker_network_args(s, name=name, subnet=subnet, ip_range=ip_range)
        )
        if code == 0:
            return
    raise SandboxEnvironmentError(f"cannot create the attempt network: {last.strip()[:200]}")


def _checked_work_dir(repo_dir: Path) -> Path:
    if repo_dir.is_symlink():
        raise SandboxWorkDirError("work directory is a link")
    return repo_dir.resolve()


async def run_attempt(
    s: SandboxSettings, *, run_token: str, repo_dir: Path, command: list[str]
) -> SandboxResult:
    """Run `command` in a fresh container whose work directory is `repo_dir`.

    The caller owns the work directory and its cleanup; the runner never writes, changes or
    deletes anything inside it. Everything in it is hostile after an attempt (names, links,
    modes, content, `.git`), so nobody may run git, a build or a script inside it afterwards:
    use the returned patch. `repo_dir` must be a real directory, not a link.

    Each attempt gets its own internal network and its own egress forwarder, both removed when
    it ends, so attempts cannot reach each other. The container is killed at the wall-clock limit.

    The patch is the difference between two snapshots the host takes itself, before the
    container starts and after it exits (see `snapshot`), computed by git in a directory the host
    owns. Ignore rules: a path is left out of both snapshots if the `.gitignore` files of the
    work directory as it was BEFORE the attempt ignore it (each file applying relative to its
    own directory, the deepest matching file deciding, the last matching line in a file
    deciding, negations honoured), unless the index in the caller's `.git` tracked that path
    before the attempt. Rules written by the attempt, `.git/info/exclude` and global excludes
    are not consulted. The hash is the SHA-256 of the patch bytes (utf-8 with surrogate escapes,
    so bytes that are not valid text survive the round trip).
    """
    check_git_version()
    repo_dir = _checked_work_dir(repo_dir)
    state = Path(tempfile.mkdtemp(prefix="tars-sandbox-"))
    try:
        git = _HostGit(state)
        await git.prepare()
        ignore = IgnoreRules()
        before, _ = await asyncio.to_thread(snapshot, repo_dir, git.objects, ignore, learn=True)
        timed_out, exit_code, logs = await _run_container(s, repo_dir, run_token, command)
        after, skipped = await asyncio.to_thread(
            snapshot, repo_dir, git.objects, ignore, learn=False
        )
        patch = (await git.diff(before.hex(), after.hex())).decode(
            "utf-8", errors="surrogateescape"
        )
    finally:
        shutil.rmtree(state, ignore_errors=True)
    return SandboxResult(
        patch=patch,
        patch_sha256=hashlib.sha256(patch.encode("utf-8", "surrogateescape")).hexdigest(),
        logs=logs,
        exit_code=exit_code,
        timed_out=timed_out,
        skipped=tuple(skipped),
    )


async def _run_container(
    s: SandboxSettings, repo_dir: Path, run_token: str, command: list[str]
) -> tuple[bool, int, str]:
    ident = secrets.token_hex(6)
    name, forwarder, network = f"tars-sbx-{ident}", f"tars-fwd-{ident}", f"tars-net-{ident}"
    per_attempt = s.model_copy(update={"network": network})
    proc: asyncio.subprocess.Process | None = None
    try:
        await _create_network(s, network)
        code, out = await _docker(s, *docker_forwarder_args(s, name=forwarder))
        if code != 0:
            raise SandboxEnvironmentError(f"cannot start the egress forwarder: {out.strip()[:200]}")
        code, out = await _docker(
            s, "network", "connect", "--alias", s.egress_host, network, forwarder
        )
        if code != 0:
            raise SandboxEnvironmentError(f"cannot connect the forwarder: {out.strip()[:200]}")
        await _wait_ready(s, forwarder)
        argv = docker_attempt_argv(
            per_attempt, name=name, work_dir=repo_dir, run_token=run_token, command=command
        )
        proc = await asyncio.create_subprocess_exec(
            s.docker_bin,
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        assert proc.stdout is not None
        sink = bytearray()
        reader = asyncio.create_task(_drain(proc.stdout, sink))
        timed_out = False
        try:
            try:
                await asyncio.wait_for(proc.wait(), timeout=s.wall_clock_s)
            except TimeoutError:
                timed_out = True
                await _docker(s, "kill", name)
                await asyncio.wait_for(proc.wait(), timeout=30)
            await reader
        finally:
            reader.cancel()
        exit_code = 137 if timed_out else int(proc.returncode or 0)
        return timed_out, exit_code, bytes(sink).decode("utf-8", errors="replace")
    finally:
        if proc is not None and proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
        await _docker(s, "rm", "-f", name)
        await _docker(s, "rm", "-f", forwarder)
        await _docker(s, "network", "rm", network)


async def reap_orphans(
    s: SandboxSettings, older_than: timedelta, *, now: float | None = None
) -> list[str]:
    """Remove containers, networks and volumes the runner labelled and abandoned.

    Only things that carry the runner's creation label AND every label in `s.labels` are
    considered, so nothing else is touched. Returns the ids removed."""
    cutoff = (time.time() if now is None else now) - older_than.total_seconds()
    removed: list[str] = []
    label_filters = [f"label={LABEL_CREATED}", *(f"label={label}" for label in s.labels)]
    fmt = '{{.ID}}\t{{.Label "' + LABEL_CREATED + '"}}'
    kinds = (
        (["ps", "-a"], ["rm", "-f"]),
        (["network", "ls"], ["network", "rm"]),
        (["volume", "ls"], ["volume", "rm"]),
    )
    for listing, removal in kinds:
        filters: list[str] = []
        for f in label_filters:
            filters += ["--filter", f]
        code, out = await _docker(s, *listing, *filters, "--format", fmt)
        if code != 0:
            continue
        for line in out.splitlines():
            ident, _, created = line.partition("\t")
            if (
                created.isdigit()
                and int(created) < cutoff
                and re.fullmatch(r"[0-9a-f]{6,64}", ident)
            ):
                code, _ = await _docker(s, *removal, ident)
                if code == 0:
                    removed.append(ident)
    return removed
