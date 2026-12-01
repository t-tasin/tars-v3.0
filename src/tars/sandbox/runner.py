"""Start one locked-down container per attempt and collect what it changed."""

import asyncio
import hashlib
import os
import secrets
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from tars.sandbox.settings import SandboxSettings

SANDBOX_UID = 10001
MAX_LOG_BYTES = 1024 * 1024
HOME_DIR = ".home"


@dataclass(frozen=True)
class SandboxResult:
    patch: str
    patch_sha256: str
    logs: str
    exit_code: int
    timed_out: bool


def docker_run_args(s: SandboxSettings, *, name: str, work_dir: Path, run_token: str) -> list[str]:
    """The arguments after `docker` that start the attempt container (image and command are
    appended by the caller). The container has no capabilities, no privilege escalation, a
    read-only root, one writable work directory, bounded CPU, memory and processes, and a
    route only to the internal network that holds the egress forwarder."""
    args = [
        "run",
        "--name",
        name,
        "--pull=never",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={s.tmp_size}",
        "--user",
        f"{SANDBOX_UID}:{SANDBOX_UID}",
        "--cpus",
        str(s.cpus),
        "--memory",
        s.memory,
        "--memory-swap",
        s.memory,
        "--pids-limit",
        str(s.pids_limit),
        "--network",
        s.network,
        "-v",
        f"{work_dir}:/work:rw",
        "--workdir",
        "/work",
    ]
    for label in ("tars.sandbox=attempt", *s.labels):
        args += ["--label", label]
    for env in (
        f"ANTHROPIC_BASE_URL=http://{s.egress_host}:{s.egress_port}",
        f"ANTHROPIC_API_KEY={run_token}",
        f"TARS_RUN_TOKEN={run_token}",
        f"HOME=/work/{HOME_DIR}",
    ):
        args += ["-e", env]
    return args


async def _drain(stream: asyncio.StreamReader, sink: bytearray) -> None:
    """Read to the end, keeping at most MAX_LOG_BYTES so a chatty container cannot fill memory."""
    while chunk := await stream.read(65536):
        room = MAX_LOG_BYTES - len(sink)
        if room > 0:
            sink += chunk[:room]


async def _docker(s: SandboxSettings, *args: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        s.docker_bin,
        *args,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await proc.wait()


def _host_git_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    }


async def _git(repo_dir: Path, *args: str) -> bytes:
    git_dir = repo_dir / ".git"
    proc = await asyncio.create_subprocess_exec(
        "git",
        f"--git-dir={git_dir}",
        f"--work-tree={repo_dir}",
        "-c",
        "core.fsmonitor=false",
        "-c",
        f"core.hooksPath={os.devnull}",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_host_git_env(),
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {err.decode(errors='replace').strip()}")
    return out


def _reset_git_info(repo_dir: Path) -> None:
    info = repo_dir / ".git" / "info"
    info.mkdir(parents=True, exist_ok=True)
    for entry in ("attributes", "exclude"):
        path = info / entry
        if path.is_symlink():
            path.unlink()
    (info / "attributes").write_text("* -filter\n")
    (info / "exclude").write_text(f"/{HOME_DIR}/\n")


async def _patch_of(repo_dir: Path) -> str:
    """`git diff --binary` of the work directory, taken by the host after the container exited.

    The attempt controlled everything under the work directory, including `.git`, so the host
    git runs without hooks, fsmonitor, external diff or text conversion, and with the attribute
    file overwritten so that no `filter=` driver named in the repository's own configuration
    can run."""
    _reset_git_info(repo_dir)
    await _git(repo_dir, "add", "--intent-to-add", "--all", "--", ".")
    patch = await _git(repo_dir, "diff", "--binary", "--no-ext-diff", "--no-textconv")
    return patch.decode("utf-8", errors="surrogateescape")


def _prepare_work_dir(repo_dir: Path) -> Path:
    """Make sure the container's home directory exists and the sandbox user can write to it."""
    repo_dir = repo_dir.resolve()
    home = repo_dir / HOME_DIR
    home.mkdir(exist_ok=True)
    home.chmod(0o777)
    return repo_dir


async def run_attempt(
    s: SandboxSettings, *, run_token: str, repo_dir: Path, command: list[str]
) -> SandboxResult:
    """Run `command` in a fresh container whose work directory is `repo_dir`.

    The container is killed at the wall-clock limit. The returned patch is what the attempt
    changed in `repo_dir`; the hash is the SHA-256 of the patch bytes (utf-8 with surrogate
    escapes, so bytes that are not valid text survive the round trip)."""
    repo_dir = _prepare_work_dir(repo_dir)
    name = f"tars-sbx-{secrets.token_hex(6)}"
    args = docker_run_args(s, name=name, work_dir=repo_dir, run_token=run_token)
    proc = await asyncio.create_subprocess_exec(
        s.docker_bin,
        *args,
        s.image,
        *command,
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
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
        reader.cancel()
        await _docker(s, "rm", "-f", name)
    exit_code = 137 if timed_out else int(proc.returncode or 0)
    patch = await _patch_of(repo_dir)
    return SandboxResult(
        patch=patch,
        patch_sha256=hashlib.sha256(patch.encode("utf-8", "surrogateescape")).hexdigest(),
        logs=bytes(sink).decode("utf-8", errors="replace"),
        exit_code=exit_code,
        timed_out=timed_out,
    )
