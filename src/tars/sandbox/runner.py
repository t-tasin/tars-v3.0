"""Start one locked-down container per attempt and collect what it changed."""

import asyncio
import functools
import hashlib
import json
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
    MAX_SKIPPED,
    IgnoreRules,
    SandboxWorkDirError,
    SkippedPath,
    snapshot,
)
from tars.sandbox.workdir import (
    SANDBOX_UID,
    check_caller,
    check_checkout_path,
    check_work_dir,
    prepare_work_dir,
)

__all__ = [
    "SandboxEnvironmentError",
    "SandboxResult",
    "SandboxWorkDirError",
    "SkippedPath",
    "check_engine",
    "docker_forwarder_args",
    "docker_run_args",
    "prepare_work_dir",
    "reap_orphans",
    "remove_work_dir",
    "run_attempt",
]

MAX_LOG_BYTES = 1024 * 1024
MAX_PATCH_BYTES = 64 * 1024 * 1024
MIN_GIT = (2, 32)
# Older Docker Engines forward DNS queries from an internal network through the host's own
# resolver when that resolver is on a loopback address (CVE-2024-29018), so a name lookup
# could carry data out. 25.0.5 is the first release of a current line with the fix.
MIN_ENGINE = (25, 0, 5)
# Exactly three dot-separated ASCII numbers of at most four digits, no leading zero, no
# suffix of any kind: pre-releases (`-rc1`, `-RC1`, `-dev`, ...), distribution builds
# (`-0ubuntu1`) and `+` build metadata are all refused, so a patched backport is refused too.
ENGINE_RE = re.compile(r"(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})", re.ASCII)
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
# How long to wait for the container client to exit after the container was killed.
KILL_WAIT_S = 30
# Bounds on the container that empties a work directory after an attempt.
CLEANUP_TIMEOUT_S = 300
CLEANUP_GRACE_S = 30  # the client is killed this long after the container's own timeout
CLEANUP_PIDS = 64
CLEANUP_MEMORY = "256m"
CLEANUP_CPUS = "1"
# Inside the clean-up container, as uid 10001: make what it owns removable, then delete
# everything it can, deepest first. Neither tool follows links it meets while recursing, and
# the root is read-only, so a link inside could only point at the container's own files.
# Failures are expected (entries the host user owns) and are left for the host.
CLEANUP_SCRIPT = (
    "chmod -R u+rwX /work 2>/dev/null; find /work -mindepth 1 -depth -delete 2>/dev/null; exit 0"
)
# The most output read from a `docker ... ls`; a listing that is longer is not acted on.
MAX_LISTING_BYTES = 4 * 1024 * 1024

LABEL_KIND = "tars.sandbox"
LABEL_CREATED = "tars.sandbox.created"
ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
TOKEN_RE = re.compile(r"^tars_rt_[A-Za-z0-9_-]{1,128}$")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,62}$")
ID_RE = re.compile(r"[0-9a-f]{6,64}")
VOLUME_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}")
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
    s = s.checked()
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
    s = s.checked()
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
    s = s.checked()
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


async def _docker_raw(
    s: SandboxSettings, *args: str, limit_s: float = 60, cap: int = 4096
) -> tuple[int, bytes, bool]:
    """Run the docker client; returns its exit code, at most `cap` bytes of output, and whether
    there was more output than that (the rest is read and dropped). 124 means it timed out."""
    proc = await asyncio.create_subprocess_exec(
        s.docker_bin,
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    out = bytearray()
    truncated = False

    async def read() -> None:
        nonlocal truncated
        while chunk := await proc.stdout.read(65536):  # type: ignore[union-attr]
            room = cap - len(out)
            if len(chunk) > room:
                truncated = True
            if room > 0:
                out.extend(chunk[:room])
        await proc.wait()

    try:
        await asyncio.wait_for(read(), limit_s)
    except TimeoutError:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        return 124, b"docker call timed out", False
    return int(proc.returncode or 0), bytes(out), truncated


async def _docker(s: SandboxSettings, *args: str, limit_s: float = 60) -> tuple[int, str]:
    code, out, _ = await _docker_raw(s, *args, limit_s=limit_s)
    return code, out.decode(errors="replace")


async def _remove(s: SandboxSettings, what: str, *args: str) -> str | None:
    """Remove one thing with the docker client. None when it is gone afterwards (removed, or
    it never existed); otherwise a description of the failure."""
    code, out = await _docker(s, *args)
    gone = ("no such", "not found")
    if code == 0 or any(g in out.lower() for g in gone):
        return None
    return f"{what} (exit {code})"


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


def _engine_version(raw: bytes) -> tuple[int, int, int] | str:
    """The Docker Engine version in `docker version --format '{{json .Server}}'` output, or a
    short description of what was found instead. Never raises on malformed output."""
    line = next((x for x in raw.decode(errors="replace").splitlines() if x[:1] == "{"), "")
    try:
        server = json.loads(line) if line else None
    except ValueError:
        return "no answer that can be read"
    components = server.get("Components") if isinstance(server, dict) else None
    if not isinstance(components, list):
        return "no component list"
    engine = next(
        (c for c in components if isinstance(c, dict) and c.get("Name") == "Engine"), None
    )
    if engine is None:
        return "no Docker Engine component"
    version = engine.get("Version")
    if not isinstance(version, str):
        return "a Docker Engine without a version"
    m = ENGINE_RE.fullmatch(version)
    if m is None:
        return f"Docker Engine {version[:40]!r}"
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


async def check_engine(s: SandboxSettings) -> tuple[int, int, int]:
    """The Docker Engine version behind `s.docker_bin`; refuses (`SandboxEnvironmentError`)
    anything that does not report a Docker `Engine` component whose version is a plain
    `MAJOR.MINOR.PATCH` (see ENGINE_RE) of MIN_ENGINE or newer: an older engine, any version
    with a suffix, podman (its client and its Docker-compatible API name no `Engine`
    component), malformed output, or an engine that cannot be asked. One floor for every
    line: a patched older line or a distribution's backport is refused too."""
    floor = ".".join(map(str, MIN_ENGINE))
    code, out, _ = await _docker_raw(
        s, "version", "--format", "{{json .Server}}", limit_s=30, cap=65536
    )
    found = _engine_version(out) if code == 0 else "no answer"
    if isinstance(found, tuple) and found >= MIN_ENGINE:
        return found
    if isinstance(found, tuple):
        found = "Docker Engine " + ".".join(map(str, found))
    raise SandboxEnvironmentError(
        f"Docker Engine {floor} or newer is required (found {found}): older engines "
        "forward DNS from internal networks, and other engines lack the network options used"
    )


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

    The container runs as uid 10001, and on Linux a bind mount keeps the host's owners and
    modes, so before anything is created the work directory is checked (`check_work_dir`): if
    that user could not change the directory or an existing entry in it, judged by owner and
    mode bits, the attempt is refused with `SandboxWorkDirError`. `prepare_work_dir` makes a
    checkout pass, without root; the runner never does it itself.

    The engine must be Docker Engine 25.0.5 or newer (`check_engine`), asked before anything
    is created. Each attempt gets its own internal network and its own egress forwarder, both
    removed when it ends, so attempts cannot reach each other. The container is killed at the
    wall-clock limit.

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
    s = s.checked()
    check_git_version()
    repo_dir = _checked_work_dir(repo_dir)
    await asyncio.to_thread(check_work_dir, repo_dir)
    await check_engine(s)
    state = Path(tempfile.mkdtemp(prefix="tars-sandbox-"))
    try:
        git = _HostGit(state)
        await git.prepare()
        ignore = IgnoreRules()
        before, before_skipped = await asyncio.to_thread(
            snapshot, repo_dir, git.objects, ignore, learn=True
        )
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
        skipped=tuple(_merge_skips(before_skipped, skipped)),
    )


def _merge_skips(before: list[SkippedPath], after: list[SkippedPath]) -> list[SkippedPath]:
    """Everything left out, from both snapshots: what the attempt left behind, then what was
    already unreadable or special before it started and is not reported again afterwards."""
    seen = {(p.path, p.reason) for p in after}
    earlier = [
        SkippedPath(p.path, f"{p.reason} (before the attempt)")
        for p in before
        if (p.path, p.reason) not in seen
    ]
    return [*after, *earlier]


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
                try:
                    await asyncio.wait_for(proc.wait(), timeout=KILL_WAIT_S)
                except TimeoutError as e:
                    raise SandboxEnvironmentError(
                        "the container client did not exit after the container was killed"
                    ) from e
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
        # All three removals are tried. A container that may still be running must not have
        # its work directory read as a finished result, so a failure is an error.
        failed = [
            f
            for f in (
                await _remove(s, f"container {name}", "rm", "-f", name),
                await _remove(s, f"forwarder {forwarder}", "rm", "-f", forwarder),
                await _remove(s, f"network {network}", "network", "rm", network),
            )
            if f
        ]
        if failed:
            raise SandboxEnvironmentError("could not be removed: " + "; ".join(failed))


def docker_cleanup_args(s: SandboxSettings, *, name: str, work_dir: Path) -> list[str]:
    """The arguments after `docker` for the container that empties a work directory: the
    attempt image, as uid 10001, no network, no capabilities, a read-only root, bounded
    processes, memory, CPU, open files and time (its own `timeout` as a second line)."""
    s = s.checked()
    if not NAME_RE.match(name):
        raise ValueError("the container name is not a plain name")
    source = _checked_mount_source(work_dir)
    return [
        "run",
        "--name", name,
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--user", f"{SANDBOX_UID}:{SANDBOX_UID}",
        "--pids-limit", str(CLEANUP_PIDS),
        "--memory", CLEANUP_MEMORY,
        "--memory-swap", CLEANUP_MEMORY,
        "--cpus", CLEANUP_CPUS,
        "--ulimit", f"nofile={NOFILE_LIMIT}:{NOFILE_LIMIT}",
        "--log-driver", "json-file",
        "--log-opt", f"max-size={LOG_MAX_SIZE}",
        "--log-opt", "max-file=1",
        "--mount", f"type=bind,src={source},dst=/work",
        "--workdir", "/work",
        *_labels(s, "cleanup", int(time.time())),
        "--", s.image,
        "timeout", f"--kill-after={WALL_CLOCK_GRACE_S}", "--", str(CLEANUP_TIMEOUT_S),
        "sh", "-c", CLEANUP_SCRIPT,
    ]  # fmt: skip


REPLACED_BY_LINK = (
    "the work directory is no longer a directory (it was replaced by a link); nothing was "
    "removed through the link"
)


def _remove_tree(work_dir: Path) -> list[SkippedPath]:
    """Remove the tree on the host, never following a link: `shutil.rmtree` works by
    descriptor on this platform (it refuses to run where it cannot). Returns what could not be
    removed, bounded like the snapshot's skipped list."""
    if not shutil.rmtree.avoids_symlink_attacks:
        raise SandboxEnvironmentError("this platform cannot remove a tree without following links")
    problems: list[SkippedPath] = []
    dropped = 0

    def failed(_func: object, path: str | os.PathLike[str], exc: BaseException) -> None:
        nonlocal dropped
        where = os.path.relpath(os.fspath(path), work_dir)
        reason = os.strerror(exc.errno or 0) if isinstance(exc, OSError) else type(exc).__name__
        if where == "." and os.path.islink(work_dir):
            # rmtree refuses a top that is a link with an error that carries no errno
            where, reason = "", REPLACED_BY_LINK
        else:
            reason = f"cannot remove ({reason})"
        if len(problems) < MAX_SKIPPED:
            problems.append(SkippedPath(where, reason))
        else:
            dropped += 1

    shutil.rmtree(work_dir, onexc=failed)
    if dropped:
        problems.append(SkippedPath("", f"{dropped} further paths are not listed"))
    return problems


async def remove_work_dir(s: SandboxSettings, work_dir: Path) -> list[SkippedPath]:
    """Remove a work directory after an attempt, including what the attempt created as uid
    10001 (on Linux the caller cannot empty a directory that user made with mode 0755).

    `work_dir` must pass the same path rules as `prepare_work_dir` (a plain absolute path to a
    real directory, not a link); the engine must pass `check_engine`; the caller must not run
    as the sandbox user (`check_caller`). A throwaway container
    runs as uid 10001 with no network, a read-only root, no capabilities and bounded resources
    and time (`docker_cleanup_args`); it makes what it owns removable and deletes what it can.
    It is removed by name afterwards on every path, a timeout included; if it cannot be
    removed, `SandboxEnvironmentError`. Then the host removes what is left without following
    a link (`_remove_tree`).

    Returns what could not be removed, and a note if the container did not finish or failed;
    an empty list means the work directory is gone. Not handled: a mount point the caller
    placed inside the tree after the attempt (the host removal would descend into it; the
    check before an attempt refuses one)."""
    s = s.checked()
    check_caller()
    check_checkout_path(work_dir)
    _checked_mount_source(work_dir)
    await check_engine(s)
    name = f"tars-cln-{secrets.token_hex(6)}"
    notes: list[SkippedPath] = []
    try:
        code, out, _ = await _docker_raw(
            s,
            *docker_cleanup_args(s, name=name, work_dir=work_dir),
            limit_s=CLEANUP_TIMEOUT_S + CLEANUP_GRACE_S,
        )
    finally:
        failed = await _remove(s, f"clean-up container {name}", "rm", "-f", name)
        if failed:
            raise SandboxEnvironmentError("could not be removed: " + failed)
    if code == 124:
        notes.append(SkippedPath("", "the clean-up container did not finish in time"))
    elif code != 0:
        text = out.decode(errors="replace").strip()[:200]
        notes.append(SkippedPath("", f"the clean-up container failed (exit {code}): {text}"))
    return [*await asyncio.to_thread(_remove_tree, work_dir), *notes]


async def reap_orphans(
    s: SandboxSettings, older_than: timedelta, *, now: float | None = None
) -> list[str]:
    """Remove containers, networks and volumes the runner labelled and abandoned.

    Only things that carry the runner's creation label AND every label in `s.labels` are
    considered, so nothing else is touched. Returns the ids (volumes: names) removed.

    A listing is read in full or not at all: if the output is longer than MAX_LISTING_BYTES the
    last line may be cut inside its timestamp, so nothing is removed for that kind and
    `SandboxEnvironmentError` says so (what earlier kinds already removed is in the message)."""
    s = s.checked()
    cutoff = (time.time() if now is None else now) - older_than.total_seconds()
    removed: list[str] = []
    filters: list[str] = []
    for f in (f"label={LABEL_CREATED}", *(f"label={label}" for label in s.labels)):
        filters += ["--filter", f]
    label = f'{{{{.Label "{LABEL_CREATED}"}}}}'
    kinds = (
        (["ps", "-a"], ["rm", "-f"], "{{.ID}}", ID_RE),
        (["network", "ls"], ["network", "rm"], "{{.ID}}", ID_RE),
        (["volume", "ls"], ["volume", "rm"], "{{.Name}}", VOLUME_NAME_RE),
    )
    for listing, removal, field, ident_re in kinds:
        code, raw, truncated = await _docker_raw(
            s, *listing, *filters, "--format", f"{field}\t{label}", cap=MAX_LISTING_BYTES
        )
        if code != 0:
            continue
        if truncated:
            raise SandboxEnvironmentError(
                f"the {listing[0]} listing is too long to read in full; nothing was removed "
                f"from it (already removed: {', '.join(removed) or 'none'})"
            )
        for line in raw.decode(errors="replace").splitlines():
            ident, _, created = line.partition("\t")
            if created.isdigit() and int(created) < cutoff and ident_re.fullmatch(ident):
                code, _ = await _docker(s, *removal, ident)
                if code == 0:
                    removed.append(ident)
    return removed
