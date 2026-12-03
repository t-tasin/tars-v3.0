"""Settings for the container that runs one agent attempt.

Every value ends up on a `docker run` command line, so each is checked when the object is
built: a value that could weaken the container (a host network, a zero limit that means
"unlimited", an extra mount option, an image name that parses as a flag) is refused there.

Building is not enough, because `model_copy(update=...)` and `model_construct` skip the checks.
Code that turns settings into an argument list therefore calls `checked()` first, which
validates the values again and returns a fresh, validated object.
"""

import ipaddress
import re
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

MAX_CPUS = 32.0
MAX_PIDS = 8192
MAX_WALL_CLOCK_S = 24 * 3600
MAX_MEMORY_BYTES = 64 * 1024**3
MAX_TMP_BYTES = 16 * 1024**3
RESERVED_NETWORKS = frozenset({"host", "bridge", "none", "default"})
UNITS = {"b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}

SIZE_RE = re.compile(r"^([1-9][0-9]{0,9})([bkmg])$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
LABEL_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,62}=[A-Za-z0-9_.-]{0,63}$")
# Labels the runner puts on what it creates; the caller may not set these keys.
RESERVED_LABEL_KEY = "tars.sandbox"
# A pool must sit inside one of these (RFC 1918), which leaves out unspecified, loopback,
# link-local, multicast, the tailnet range 100.64.0.0/10 and every public range.
POOL_BLOCKS = tuple(
    ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
SUBNET_POOL_RE = re.compile(r"^(\d{1,3})\.(\d{1,3})\.0\.0/16$")
# name[:tag] or name@sha256:<digest>, with an optional registry (host[:port]) and path.
IMAGE_RE = re.compile(
    r"^[a-z0-9][a-z0-9._-]*(:[0-9]+)?(/[a-z0-9][a-z0-9._-]*)*(:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?"
    r"(@sha256:[0-9a-f]{64})?$"
)
DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
SOCAT_DIGEST = (
    "alpine/socat@sha256:c95c67c1b4860a195bb2ea1351cb8388e1ec1bf4636633ccac7e0d19661ed5fe"
)


def size_bytes(value: str) -> int:
    m = SIZE_RE.match(value)
    if not m:
        raise ValueError("a size is digits and one unit letter (b, k, m or g), nothing else")
    return int(m.group(1)) * UNITS[m.group(2)]


class SandboxSettings(BaseModel):
    """How one sandbox container is limited. Every field has a safe default except the image."""

    model_config = ConfigDict(frozen=True)

    image: str
    cpus: float = 2.0
    memory: str = "4g"
    pids_limit: int = 512
    wall_clock_s: int = 1800
    tmp_size: str = "512m"
    network: str = "tars_sandbox_internal"
    egress_host: str = "egress"
    egress_port: int = 8101
    # Where the per-attempt forwarder sends traffic: the model gateway's address and port, and
    # the existing bridge network on which the forwarder (alone) can reach it.
    gateway_address: str = "gateway"
    gateway_port: int = 8101
    upstream_network: str = "tars_sandbox_upstream"
    forwarder_image: str = SOCAT_DIGEST
    # Each attempt gets a random /28 inside this /16 for its own internal network.
    subnet_pool: str = "10.89.0.0/16"
    # The docker client to run: an absolute path, or `docker` found on PATH. Only Docker Engine
    # is supported (the network options are Docker's own); the runner asks the engine what it
    # is before every attempt and refuses anything else.
    docker_bin: str = "docker"
    # Extra `key=value` labels put on everything the runner creates, so it can be found again.
    labels: tuple[str, ...] = ()
    # Only tests set this: an image without a digest can change under the same name.
    allow_unpinned_image: bool = False

    def checked(self) -> Self:
        """A validated copy built from this object's values; raises `ValidationError` (a
        `ValueError`) if any value, however it got there, would not pass construction."""
        return type(self).model_validate(self.model_dump())

    @field_validator("cpus")
    @classmethod
    def _cpus(cls, v: float) -> float:
        if not 0 < v <= MAX_CPUS:
            raise ValueError(f"cpus must be above 0 and at most {MAX_CPUS}")
        return v

    @field_validator("pids_limit")
    @classmethod
    def _pids(cls, v: int) -> int:
        if not 1 <= v <= MAX_PIDS:
            raise ValueError(f"pids_limit must be between 1 and {MAX_PIDS}")
        return v

    @field_validator("wall_clock_s")
    @classmethod
    def _wall(cls, v: int) -> int:
        if not 1 <= v <= MAX_WALL_CLOCK_S:
            raise ValueError(f"wall_clock_s must be between 1 and {MAX_WALL_CLOCK_S}")
        return v

    @field_validator("egress_port", "gateway_port")
    @classmethod
    def _port(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError("a port is between 1 and 65535")
        return v

    @field_validator("memory")
    @classmethod
    def _memory(cls, v: str) -> str:
        if size_bytes(v) > MAX_MEMORY_BYTES:
            raise ValueError("memory is above the allowed maximum")
        return v

    @field_validator("tmp_size")
    @classmethod
    def _tmp(cls, v: str) -> str:
        if size_bytes(v) > MAX_TMP_BYTES:
            raise ValueError("tmp_size is above the allowed maximum")
        return v

    @field_validator("network", "upstream_network")
    @classmethod
    def _network(cls, v: str) -> str:
        if not NAME_RE.match(v) or v.lower() in RESERVED_NETWORKS:
            raise ValueError("a network name is a plain name and not host, bridge, none or default")
        return v

    @field_validator("egress_host", "gateway_address")
    @classmethod
    def _host(cls, v: str) -> str:
        if not HOST_RE.match(v):
            raise ValueError("a host is a plain name or an IPv4 address")
        return v

    @field_validator("forwarder_image")
    @classmethod
    def _forwarder_image(cls, v: str) -> str:
        if not IMAGE_RE.match(v) or not DIGEST_RE.search(v):
            raise ValueError("the forwarder image must be pinned by digest")
        return v

    @field_validator("subnet_pool")
    @classmethod
    def _pool(cls, v: str) -> str:
        m = SUBNET_POOL_RE.match(v)
        if not m or int(m.group(1)) > 255 or int(m.group(2)) > 255:
            raise ValueError("the subnet pool is a /16 such as 10.89.0.0/16")
        net = ipaddress.ip_network(v)
        if not any(net.subnet_of(block) for block in POOL_BLOCKS):  # type: ignore[arg-type]
            raise ValueError(
                "the subnet pool must be a private range (10/8, 172.16/12, 192.168/16)"
            )
        return v

    @field_validator("docker_bin")
    @classmethod
    def _docker_bin(cls, v: str) -> str:
        if v != "docker" and not (v.startswith("/") and "\0" not in v):
            raise ValueError("docker_bin is an absolute path or docker (podman is not supported)")
        return v

    @field_validator("labels")
    @classmethod
    def _labels(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for label in v:
            if not LABEL_RE.match(label):
                raise ValueError("a label is key=value with plain characters")
            key = label.split("=", 1)[0]
            if key == RESERVED_LABEL_KEY or key.startswith(RESERVED_LABEL_KEY + "."):
                raise ValueError(f"label keys under {RESERVED_LABEL_KEY} are reserved")
        return v

    @model_validator(mode="after")
    def _image(self) -> Self:
        if self.image.startswith("-") or not IMAGE_RE.match(self.image):
            raise ValueError("the image is not a plain image reference")
        if not self.allow_unpinned_image and not DIGEST_RE.search(self.image):
            raise ValueError("the image must be pinned by digest (name@sha256:...)")
        return self
