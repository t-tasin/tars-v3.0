"""Settings for the container that runs one agent attempt."""

from pydantic import BaseModel, ConfigDict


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
    # The docker client to run; tests substitute a stand-in.
    docker_bin: str = "docker"
    # Extra `key=value` labels put on the container, so a caller can find what it started.
    labels: tuple[str, ...] = ()
