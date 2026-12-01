"""Start one locked-down container per attempt and collect what it changed."""

import asyncio
import hashlib
import os
import secrets
import shutil
import stat
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from tars.sandbox.settings import SandboxSettings

SANDBOX_UID = 10001
MAX_LOG_BYTES = 1024 * 1024
# The container's home is its own memory-backed directory, not a path in the work directory,
# so the host never creates or changes anything inside the directory the attempt controls.
HOME_PATH = "/home/sandbox"
# Limits on what the host reads back from the work directory after an attempt.
MAX_FILES = 200_000
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_PATCH_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 100


class SandboxWorkDirError(Exception):
    """The work directory was not safe to read back (a link where a directory must be, or more
    files or bytes than the limits allow). The attempt's result is not trusted."""


@dataclass(frozen=True)
class SandboxResult:
    patch: str
    patch_sha256: str
    logs: str
    exit_code: int
    timed_out: bool
    # Paths left out of the patch: nested repositories, special files, oversized files.
    skipped: tuple[str, ...] = ()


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
        "--tmpfs",
        f"{HOME_PATH}:rw,exec,nosuid,size={s.tmp_size},uid={SANDBOX_UID},gid={SANDBOX_UID},mode=0700",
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
        f"HOME={HOME_PATH}",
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


def _scan(root: Path) -> tuple[list[bytes], list[str]]:
    """List what a patch may contain: regular files and symbolic links (recorded as links,
    never read through), found without following any link.

    Directories are opened relative to their parent's descriptor with O_NOFOLLOW. A directory
    that holds an entry named `.git` (a nested repository or a gitlink) is not entered, and the
    top-level `.git` is never touched. Devices, pipes and sockets are not opened, since opening
    a pipe can block the host. Names are treated as bytes."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    files: list[bytes] = []
    skipped: list[str] = []

    def walk(dfd: int, rel: bytes, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise SandboxWorkDirError("work directory is nested too deeply")
        with os.scandir(dfd) as it:
            entries = sorted(it, key=lambda e: e.name)
        names = {e.name.lower() for e in entries}
        if rel and (".git" in names or "git~1" in names):
            skipped.append(os.fsdecode(rel))
            return
        for entry in entries:
            name = os.fsencode(entry.name)
            path = rel + b"/" + name if rel else name
            if entry.name.lower() in (".git", "git~1"):
                continue
            st = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(st.st_mode):
                try:
                    child = os.open(entry.name, flags, dir_fd=dfd)
                except OSError:
                    skipped.append(os.fsdecode(path))
                    continue
                try:
                    walk(child, path, depth + 1)
                finally:
                    os.close(child)
            elif stat.S_ISLNK(st.st_mode) or (
                stat.S_ISREG(st.st_mode) and st.st_size <= MAX_FILE_BYTES
            ):
                if len(files) >= MAX_FILES:
                    raise SandboxWorkDirError("work directory holds too many files")
                files.append(path)
            else:
                skipped.append(os.fsdecode(path))

    try:
        top = os.open(root, flags)
    except OSError as e:
        raise SandboxWorkDirError("work directory cannot be opened without following a link") from e
    try:
        walk(top, b"", 0)
    finally:
        os.close(top)
    return files, skipped


GIT_CONFIG_FLAGS = [
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "core.symlinks=true",
    "-c", "core.attributesFile=/dev/null",
    "-c", "core.excludesFile=/dev/null",
    "-c", "core.autocrlf=false",
    "-c", "protocol.allow=never",
    "-c", "submodule.recurse=false",
    "-c", "diff.ignoreSubmodules=all",
]  # fmt: skip
GIT_DIFF_FLAGS = [
    "--cached", "--binary", "--no-color", "--no-renames",
    "--no-ext-diff", "--no-textconv", "--ignore-submodules=all",
]  # fmt: skip
# Highest-precedence attributes: no repository file can name a filter, conversion or encoding.
GIT_ATTRIBUTES = "* -text -filter -ident -working-tree-encoding\n"


class _HostGit:
    """Git run on the host over a work directory the attempt controls.

    The attempt's own `.git` is never used: objects and the index live in a git directory the
    host created outside the work directory, no configuration is read from anywhere, and only
    the file list produced by `_scan` is added. The environment holds nothing but what git
    needs: a minimal PATH, an empty home and the host-owned paths."""

    def __init__(self, state: Path, work_dir: Path) -> None:
        self.git = shutil.which("git") or "git"
        self.work_dir = work_dir
        self.git_dir = state / "gitdir"
        (state / "home").mkdir()
        self.env = {
            "PATH": f"{Path(self.git).parent}:/usr/bin:/bin",
            "HOME": str(state / "home"),
            "GIT_DIR": str(self.git_dir),
            "GIT_WORK_TREE": str(work_dir),
            "GIT_INDEX_FILE": str(state / "index"),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LITERAL_PATHSPECS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        }

    async def run(self, *args: str, stdin: bytes | None = None, cap: int = 1 << 20) -> bytes:
        proc = await asyncio.create_subprocess_exec(
            self.git,
            *GIT_CONFIG_FLAGS,
            *args,
            cwd=self.work_dir if args[0] != "init" else self.git_dir.parent,
            env={
                k: v
                for k, v in self.env.items()
                if args[0] != "init" or k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
            },
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        sink = bytearray()

        async def feed() -> None:
            if stdin is not None and proc.stdin is not None:
                proc.stdin.write(stdin)
                with suppress(ConnectionError):
                    await proc.stdin.drain()
                proc.stdin.close()

        async def read() -> None:
            while chunk := await proc.stdout.read(65536):  # type: ignore[union-attr]
                sink.extend(chunk)
                if len(sink) > cap:
                    proc.kill()
                    raise SandboxWorkDirError("the patch is larger than the limit")

        try:
            await asyncio.gather(feed(), read())
            await proc.wait()
        finally:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        if proc.returncode != 0:
            raise SandboxWorkDirError(f"git {args[0]} failed")
        return bytes(sink)

    def _write_attributes(self) -> None:
        (self.git_dir / "info").mkdir(exist_ok=True)
        (self.git_dir / "info" / "attributes").write_text(GIT_ATTRIBUTES)

    async def prepare(self) -> None:
        await self.run("init", "--bare", "--quiet", "--template=", str(self.git_dir))
        await asyncio.to_thread(self._write_attributes)

    async def snapshot(self) -> tuple[str, tuple[str, ...]]:
        """The tree of the work directory as it is now, and the paths that were left out."""
        files, skipped = await asyncio.to_thread(_scan, self.work_dir)
        await self.run("read-tree", "--empty")
        if files:
            await self.run(
                "add", "--force", "--pathspec-from-file=-", "--pathspec-file-nul",
                stdin=b"\0".join(files) + b"\0",
            )  # fmt: skip
        tree = (await self.run("write-tree")).decode().strip()
        return tree, tuple(skipped)

    async def diff_against(self, tree: str) -> bytes:
        return await self.run("diff", *GIT_DIFF_FLAGS, tree, cap=MAX_PATCH_BYTES)


async def _docker(s: SandboxSettings, *args: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        s.docker_bin,
        *args,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await proc.wait()


def _checked_work_dir(repo_dir: Path) -> Path:
    if repo_dir.is_symlink():
        raise SandboxWorkDirError("work directory is a link")
    return repo_dir.resolve()


async def run_attempt(
    s: SandboxSettings, *, run_token: str, repo_dir: Path, command: list[str]
) -> SandboxResult:
    """Run `command` in a fresh container whose work directory is `repo_dir`.

    The container is killed at the wall-clock limit. The patch is what the attempt changed in
    the work directory, computed by the host from a snapshot taken before the container started
    and one taken after it exited, in a git directory outside the work directory. The hash is
    the SHA-256 of the patch bytes (utf-8 with surrogate escapes, so bytes that are not valid
    text survive the round trip). `repo_dir` must be a real directory, not a link.
    """
    repo_dir = _checked_work_dir(repo_dir)
    state = Path(tempfile.mkdtemp(prefix="tars-sandbox-"))
    try:
        git = _HostGit(state, repo_dir)
        await git.prepare()
        baseline, _ = await git.snapshot()
        timed_out, exit_code, logs = await _run_container(s, repo_dir, run_token, command)
        _, skipped = await git.snapshot()
        patch = (await git.diff_against(baseline)).decode("utf-8", errors="surrogateescape")
    finally:
        shutil.rmtree(state, ignore_errors=True)
    return SandboxResult(
        patch=patch,
        patch_sha256=hashlib.sha256(patch.encode("utf-8", "surrogateescape")).hexdigest(),
        logs=logs,
        exit_code=exit_code,
        timed_out=timed_out,
        skipped=skipped,
    )


async def _run_container(
    s: SandboxSettings, repo_dir: Path, run_token: str, command: list[str]
) -> tuple[bool, int, str]:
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
    return timed_out, exit_code, bytes(sink).decode("utf-8", errors="replace")
