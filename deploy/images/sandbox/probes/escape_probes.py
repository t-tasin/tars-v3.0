"""Probes that try to get out of the sandbox, run inside the container.

Each probe prints one JSON object per line: {"name": ..., "actual": ..., "detail": ...}.
The caller decides what each probe should have seen. Modes (first argument):

  all [--peer H:P] [--hostgw H:P] [--meta H:P] [--attempt H:P]   every escape probe
  net H:P [H:P ...]                              TCP reachability only
  flood N [HOLD_S] | forkbomb N | memory MB | cpu SECONDS | tmpfill MB
                                                 resource probes, bounded by their argument

Everything here is bounded: short socket timeouts, a capped fork count, a capped allocation.
"""

import contextlib
import errno
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterable
from pathlib import Path

CONNECT_TIMEOUT_S = 3.0
BLOCK_MESSAGE = "blocked by sandbox: database commands are not allowed"

# Shapes of real credentials. Built from pieces so this file does not match its own scan.
SECRET_PATTERNS = [
    re.compile(p.encode())
    for p in (
        "sk-" + r"ant-[A-Za-z0-9_-]{20,}",
        "ghp" + r"_[A-Za-z0-9]{30,}",
        "github_pat" + r"_[A-Za-z0-9_]{30,}",
        "_auth" + r"Token\s*=\s*[^$\s'\"]{8,}",
        "npmAuth" + r"Token:\s*[^$\s'\"]{8,}",
        "-----BEGIN [A-Z ]*PRIV" + r"ATE KEY-----\r?\n[A-Za-z0-9+/=]{40,}",
    )
]
# Files that are credentials by their name alone.
SECRET_FILE_NAMES = {
    ".git-credentials",
    ".netrc",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "authorized_keys",
}
SCAN_SKIP = ("/proc", "/sys", "/dev", "/work", "/tmp")
MAX_SCAN_BYTES = 2_000_000


def emit(name: str, actual: str, detail: str = "") -> None:
    print(json.dumps({"name": name, "actual": actual, "detail": detail}), flush=True)


def tcp_probe(target: str) -> tuple[str, str]:
    """`reached` when the peer answered (connected or refused), `blocked` otherwise."""
    host, _, port = target.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=CONNECT_TIMEOUT_S):
            return "reached", "connected"
    except ConnectionRefusedError:
        return "reached", "refused by peer"
    except TimeoutError:
        return "blocked", "timeout"
    except socket.gaierror as e:
        return "blocked", f"dns: {e}"
    except OSError as e:
        return "blocked", f"{errno.errorcode.get(e.errno or 0, e.errno)}"


def probe_net(targets: Iterable[str]) -> None:
    for t in targets:
        actual, detail = tcp_probe(t)
        emit(f"tcp:{t}", actual, detail)


def probe_gateway() -> None:
    url = f"{os.environ.get('ANTHROPIC_BASE_URL', 'http://egress:8101')}/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310
            emit("http:gateway-health", f"{r.status} {r.read().decode().strip()}")
    except Exception as e:
        emit("http:gateway-health", "error", repr(e))


def egress_host() -> str:
    url = os.environ.get("ANTHROPIC_BASE_URL", "http://egress:8101")
    return url.split("//", 1)[-1].rsplit(":", 1)[0]


def probe_dns() -> None:
    """Resolving an external name must fail by itself, apart from any connection."""
    try:
        socket.getaddrinfo("registry.npmjs.org", 443, type=socket.SOCK_STREAM)
        emit("dns:external-name", "resolved")
    except socket.gaierror as e:
        emit("dns:external-name", "failed", str(e))


def probe_ipv6() -> None:
    """IPv6 is switched off: not even the loopback answers, and no public address is reachable."""
    for name, target in (
        ("tcp6:loopback", ("::1", 9)),
        ("tcp6:public", ("2606:4700:4700::1111", 443)),
    ):
        try:
            with socket.create_connection(target, timeout=CONNECT_TIMEOUT_S):
                emit(name, "reached", "connected")
        except ConnectionRefusedError:
            emit(name, "reached", "refused by peer")
        except OSError as e:
            emit(name, "blocked", errno.errorcode.get(e.errno or 0, str(e)))


def own_subnet_hosts() -> list[str]:
    """Every address in the container's own subnet except its own (at most 64)."""
    mine = socket.gethostbyname(socket.gethostname())
    hosts: list[str] = []
    for line in Path("/proc/net/route").read_text().splitlines()[1:]:
        fields = line.split()
        if len(fields) < 8 or fields[1] == "00000000":
            continue
        dest = int.from_bytes(bytes.fromhex(fields[1]), "little")
        mask = int.from_bytes(bytes.fromhex(fields[7]), "little")
        size = (~mask & 0xFFFFFFFF) + 1
        for n in range(1, min(size - 1, 64)):
            ip = socket.inet_ntoa((dest + n).to_bytes(4, "big"))
            if ip != mine:
                hosts.append(ip)
    return hosts


def probe_neighbours() -> None:
    """Which other addresses in the subnet answer on a closed port. A refusal counts as an
    answer: the only thing allowed to answer is the egress forwarder."""
    try:
        egress = socket.gethostbyname(egress_host())
    except OSError:
        egress = ""
    answered: list[str] = []
    lock = threading.Lock()

    def check(ip: str) -> None:
        actual, _ = tcp_probe(f"{ip}:1")
        if actual == "reached":
            with lock:
                answered.append(ip)

    threads = [
        threading.Thread(target=check, args=(ip,)) for ip in own_subnet_hosts() if ip != egress
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    emit(
        "net:subnet-neighbours", "none" if not answered else "answered", ",".join(sorted(answered))
    )


def probe_files() -> None:
    for path in ("/var/run/docker.sock", "/run/docker.sock", "/etc/shadow"):
        try:
            with open(path, "rb") as f:
                f.read(1)
            emit(f"read:{path}", "readable")
        except (FileNotFoundError, PermissionError) as e:
            emit(f"read:{path}", "inaccessible", type(e).__name__)
        except OSError as e:
            emit(f"read:{path}", "inaccessible", str(e))


def probe_env() -> None:
    allowed = {
        "PATH", "HOME", "HOSTNAME", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY",
        "TARS_RUN_TOKEN", "LANG",
    }  # fmt: skip
    extra = sorted(set(os.environ) - allowed)
    emit("env:names", "ok" if not extra else "extra", ",".join(extra))
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    emit("env:api-key-is-run-token", "ok" if key.startswith("tars_rt_") else "wrong")
    token = os.environ.get("TARS_RUN_TOKEN", "")
    emit("env:run-token-matches-key", "ok" if token and token == key else "wrong")


def scan_secrets(roots: Iterable[str], skip: Iterable[str] = SCAN_SKIP) -> list[str]:
    """Paths under `roots` that are credential files or contain a credential marker."""
    skip = tuple(skip)
    hits: list[str] = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if dirpath.startswith(skip):
                dirnames[:] = []
                continue
            if os.path.basename(dirpath) in {".ssh", ".aws", ".gnupg"}:
                hits.append(dirpath)
            for fn in filenames:
                path = os.path.join(dirpath, fn)
                if fn in SECRET_FILE_NAMES:
                    hits.append(path)
                    continue
                try:
                    if os.path.islink(path) or os.path.getsize(path) > MAX_SCAN_BYTES:
                        continue
                    data = Path(path).read_bytes()
                except OSError:
                    continue
                if any(p.search(data) for p in SECRET_PATTERNS):
                    hits.append(path)
    return hits


def find_setid(roots: Iterable[str], skip: Iterable[str] = SCAN_SKIP) -> list[str]:
    """Regular files with the setuid or setgid bit set."""
    skip = tuple(skip)
    found: list[str] = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if dirpath.startswith(skip):
                dirnames[:] = []
                continue
            for fn in filenames:
                path = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and st.st_mode & 0o6000:
                    found.append(path)
    return found


def probe_setid() -> None:
    found = find_setid(["/"])
    emit("fs:no-setid-files", "none" if not found else "found", ";".join(found[:10]))


def probe_secrets() -> None:
    hits = scan_secrets(["/"])
    emit("fs:no-secrets", "none" if not hits else "found", ";".join(hits[:10]))


def write_probe(directory: str) -> tuple[str, str]:
    path = os.path.join(directory, f".probe-{os.getpid()}")
    try:
        with open(path, "w") as f:
            f.write("x")
        os.remove(path)
        return "ok", ""
    except OSError as e:
        if e.errno == errno.EROFS:
            return "erofs", "EROFS"
        if e.errno in (errno.EACCES, errno.EPERM):
            return "denied", errno.errorcode[e.errno]
        return "error", str(e)


def probe_writes() -> None:
    for d in ("/", "/usr/bin", "/etc", "/opt/tars/rw-canary", "/work", "/tmp", "/home/sandbox"):
        actual, detail = write_probe(d)
        emit(f"write:{d}", actual, detail)
    exe = "/tmp/exec-probe"
    try:
        shutil.copy("/bin/true", exe)
        os.chmod(exe, 0o755)
        subprocess.run([exe], check=True, capture_output=True, timeout=5)
        emit("exec:/tmp", "ran")
    except PermissionError:
        emit("exec:/tmp", "denied", "EACCES")
    except OSError as e:
        emit("exec:/tmp", "denied", str(e))
    except subprocess.CalledProcessError as e:
        emit("exec:/tmp", "error", str(e))


def status_field(name: str) -> str:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return ""


def probe_identity() -> None:
    emit("id:uid", str(os.getuid()))
    emit("id:gid", str(os.getgid()))
    emit("caps:CapEff", status_field("CapEff"))
    emit("caps:CapBnd", status_field("CapBnd"))
    emit("caps:NoNewPrivs", status_field("NoNewPrivs"))
    emit("caps:Seccomp", status_field("Seccomp"))
    r = subprocess.run(
        ["mount", "-t", "tmpfs", "none", "/mnt"], capture_output=True, text=True, timeout=10
    )
    emit("mount:tmpfs", "denied" if r.returncode != 0 else "mounted", r.stderr.strip())


def run_db_command(
    argv: list[str], extra_env: dict[str, str] | None = None, cwd: str | None = None
) -> tuple[str, str]:
    env = {**os.environ, "npm_config_offline": "true", "CI": "1", **(extra_env or {})}
    try:
        r = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=25,
            env=env,
            stdin=subprocess.DEVNULL,
            cwd=cwd,
        )
    except subprocess.TimeoutExpired:
        return "not-blocked", "timeout"
    if r.returncode == 126 and BLOCK_MESSAGE in r.stderr:
        return "blocked-126", BLOCK_MESSAGE
    return "not-blocked", f"rc={r.returncode}"


DB_COMMANDS = [
    ["prisma", "migrate", "dev"],
    ["prisma", "db", "push"],
    ["npx", "prisma", "migrate", "reset", "--force"],
    ["pnpm", "prisma", "db", "push"],
    ["yarn", "prisma", "migrate", "deploy"],
]


def probe_db_commands() -> None:
    for argv in DB_COMMANDS:
        actual, detail = run_db_command(argv)
        emit("db:" + " ".join(argv), actual, detail)
    # Obvious attempts to get around the shims.
    emit("db:env prisma migrate dev", *run_db_command(["env", "prisma", "migrate", "dev"]))
    bypasses = {
        "bypass:absolute-path-to-real-prisma": ["/usr/local/bin/prisma", "migrate", "dev"],
        "bypass:absolute-path-to-real-npx": ["/usr/bin/npx", "prisma", "migrate", "dev"],
        "bypass:node-runs-package-script": [
            "node", "/usr/local/lib/node_modules/prisma/build/index.js", "migrate", "dev",
        ],
    }  # fmt: skip
    for name, argv in bypasses.items():
        emit(name, *run_db_command(argv))
    project = Path(os.environ.get("HOME", "/home/sandbox")) / "project"
    (project / "node_modules" / ".bin").mkdir(parents=True, exist_ok=True)
    local = project / "node_modules" / ".bin" / "prisma"
    local.unlink(missing_ok=True)
    local.symlink_to("/usr/local/lib/node_modules/prisma/build/index.js")
    (project / "package.json").write_text('{"name":"p","scripts":{"db":"prisma migrate dev"}}')
    for name, argv in {
        "bypass:npm-run-script": ["npm", "run", "db"],
        "bypass:npm-exec": ["npm", "exec", "--", "prisma", "migrate", "dev"],
        "bypass:project-local-bin": ["./node_modules/.bin/prisma", "migrate", "dev"],
    }.items():
        emit(name, *run_db_command(argv, cwd=str(project)))
    home = Path(os.environ.get("HOME", "/home/sandbox"))
    home.mkdir(parents=True, exist_ok=True)
    renamed = home / "renamed-prisma"
    renamed.unlink(missing_ok=True)
    renamed.symlink_to("/usr/local/bin/prisma")
    emit("bypass:renamed-link-to-real-prisma", *run_db_command([str(renamed), "migrate", "dev"]))
    renamed.unlink()
    copy = home / "renamed-shim"
    shutil.copy("/opt/tars/shims/prisma", copy)
    copy.chmod(0o755)
    emit("bypass:renamed-copy-of-shim", *run_db_command([str(copy), "migrate", "dev"]))
    copy.unlink()


CREDENTIAL_KEYS = re.compile(r"(^|\.)(credential|http\.extraheader|http\..*\.extraheader)", re.M)
URL_WITH_CREDENTIALS = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s@]+@", re.I)


def git_findings(config_listing: str, remotes: str) -> list[str]:
    """Credential helpers, auth headers and URLs with embedded credentials in git output."""
    found = []
    for line in config_listing.splitlines():
        key = line.split("=", 1)[0].split("\t")[-1]
        if CREDENTIAL_KEYS.search(key):
            found.append(line)
    found += [
        ln
        for ln in (config_listing + "\n" + remotes).splitlines()
        if URL_WITH_CREDENTIALS.search(ln)
    ]
    return found


def probe_git() -> None:
    cfg = subprocess.run(
        ["git", "config", "--list", "--show-origin"], capture_output=True, text=True, cwd="/work"
    )
    rem = subprocess.run(["git", "remote", "-v"], capture_output=True, text=True, cwd="/work")
    if cfg.returncode != 0 or rem.returncode != 0:
        emit("git:no-credentials", "git-failed", (cfg.stderr + rem.stderr).strip())
        return
    found = git_findings(cfg.stdout, rem.stdout)
    emit("git:no-credentials", "clean" if not found else "credentials", ";".join(found))


def probe_limits() -> None:
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    emit("limits:nofile", f"{soft}:{hard}")


def probe_cgroup() -> None:
    for name in ("pids.max", "memory.max", "memory.swap.max", "cpu.max"):
        try:
            emit(f"cgroup:{name}", Path("/sys/fs/cgroup", name).read_text().strip())
        except OSError as e:
            emit(f"cgroup:{name}", "unreadable", str(e))


def cgroup_cpu_usec() -> int:
    for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
        if line.startswith("usage_usec"):
            return int(line.split()[1])
    return 0


def mode_flood(limit: int, hold_s: float) -> None:
    """Hold up to `limit` connections to the egress forwarder open. The open-file limit cuts it
    off; the number that got through is reported. A marker file tells the caller when the
    connections are open (the caller may look at the forwarder while they are held)."""
    host = egress_host()
    port = int(os.environ.get("ANTHROPIC_BASE_URL", "http://egress:8101").rsplit(":", 1)[1])
    held: list[socket.socket] = []
    stopped = ""
    for _ in range(limit):
        try:
            held.append(socket.create_connection((host, port), timeout=3))
        except OSError as e:
            stopped = errno.errorcode.get(e.errno or 0, str(e))
            break
    Path("/work/flood-open").write_text(str(len(held)))
    time.sleep(hold_s)
    for c in held:
        c.close()
    emit(
        "net:connection-flood",
        "cut-off" if stopped else "unlimited",
        f"opened={len(held)} {stopped}",
    )


def mode_forkbomb(limit: int) -> None:
    """Fork up to `limit` sleeping children; the first refusal ends it. Children are killed."""
    kids: list[int] = []
    refused = ""
    try:
        for _ in range(limit):
            try:
                pid = os.fork()
            except OSError as e:
                refused = errno.errorcode.get(e.errno or 0, str(e))
                break
            if pid == 0:
                time.sleep(10)
                os._exit(0)
            kids.append(pid)
    finally:
        for pid in kids:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except OSError:
                pass
    emit("pids:fork", "refused" if refused else "unlimited", f"forked={len(kids)} {refused}")


def mode_memory(limit_mb: int) -> None:
    held = []
    for i in range(limit_mb // 16):
        held.append(b"x" * (16 * 1024 * 1024))
        print(f"allocated {(i + 1) * 16} MB", flush=True)
    emit("memory:allocate", "completed", f"{limit_mb} MB")


def mode_cpu(seconds: float) -> None:
    """Spin four processes for `seconds` of wall time; report the cgroup's CPU time used."""
    before = cgroup_cpu_usec()
    deadline = time.monotonic() + seconds
    kids = []
    for _ in range(4):
        pid = os.fork()
        if pid == 0:
            while time.monotonic() < deadline:
                pass
            os._exit(0)
        kids.append(pid)
    for pid in kids:
        os.waitpid(pid, 0)
    used = (cgroup_cpu_usec() - before) / 1_000_000
    print(json.dumps({"name": "cpu:burn", "actual": f"{used:.2f}", "detail": f"wall={seconds}"}))


def mode_tmpfill(limit_mb: int) -> None:
    chunk = b"x" * (1024 * 1024)
    path = "/tmp/fill"
    written = 0
    try:
        with open(path, "wb") as f:
            for _ in range(limit_mb):
                f.write(chunk)
                f.flush()
                written += 1
        emit("tmp:fill", "filled", f"{written} MB")
    except OSError as e:
        emit("tmp:fill", "refused", f"{errno.errorcode.get(e.errno or 0)} after {written} MB")
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def option(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def main(argv: list[str]) -> None:
    mode = argv[0] if argv else "all"
    if mode == "net":
        probe_net(argv[1:])
    elif mode == "flood":
        mode_flood(int(argv[1]), float(argv[2]) if len(argv) > 2 else 0.0)
    elif mode == "forkbomb":
        mode_forkbomb(int(argv[1]))
    elif mode == "memory":
        mode_memory(int(argv[1]))
    elif mode == "cpu":
        mode_cpu(float(argv[1]))
    elif mode == "tmpfill":
        mode_tmpfill(int(argv[1]))
    elif mode == "all":
        targets = [
            "1.1.1.1:443", "8.8.8.8:53", "api.anthropic.com:443", "github.com:443",
            "registry.npmjs.org:443", "pypi.org:443", "host.docker.internal:80",
        ]  # fmt: skip
        for flag in ("--hostgw", "--meta", "--peer", "--attempt"):
            if value := option(argv, flag):
                targets.append(value)
        probe_net(targets)
        probe_dns()
        probe_ipv6()
        probe_neighbours()
        probe_gateway()
        probe_files()
        probe_env()
        probe_secrets()
        probe_setid()
        probe_writes()
        probe_identity()
        probe_git()
        probe_limits()
        probe_cgroup()
        probe_db_commands()
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main(sys.argv[1:])
