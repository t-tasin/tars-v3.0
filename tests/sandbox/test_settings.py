import pytest
from pydantic import ValidationError

from tars.sandbox.settings import SandboxSettings

DIGEST = "sha256:" + "a" * 64
GOOD = f"tars-sandbox@{DIGEST}"


def test_defaults_are_the_documented_values():
    s = SandboxSettings(image=GOOD)
    assert (s.cpus, s.memory, s.pids_limit, s.wall_clock_s, s.tmp_size) == (
        2.0,
        "4g",
        512,
        1800,
        "512m",
    )
    assert (s.network, s.egress_host, s.egress_port) == ("tars_sandbox_internal", "egress", 8101)


@pytest.mark.parametrize(
    "bad",
    [
        {"network": "host"},
        {"network": "bridge"},
        {"network": "none"},
        {"network": "default"},
        {"network": "HOST"},
        {"network": "a b"},
        {"network": "-x"},
        {"upstream_network": "host"},
        {"cpus": 0},
        {"cpus": -1},
        {"cpus": 1000},
        {"pids_limit": 0},
        {"pids_limit": -1},
        {"pids_limit": 10**9},
        {"memory": "0"},
        {"memory": "0g"},
        {"memory": "4g,exec"},
        {"memory": "-1"},
        {"memory": "999999g"},
        {"memory": "4 g"},
        {"tmp_size": "8m,exec"},
        {"tmp_size": "8m,suid"},
        {"tmp_size": "0m"},
        {"tmp_size": "8"},
        {"tmp_size": "99999g"},
        {"wall_clock_s": 0},
        {"wall_clock_s": 10**9},
        {"egress_port": 0},
        {"egress_port": 70000},
        {"egress_host": "a b"},
        {"egress_host": "-host"},
        {"gateway_address": "1.2.3.4:5"},
        {"docker_bin": "./docker"},
        {"docker_bin": "sh"},
        {"docker_bin": "docker --privileged"},
        {"docker_bin": ""},
        {"docker_bin": "podman"},
        {"labels": ("a b=c",)},
        {"labels": ("k=v,x=y",)},
        {"labels": ("=v",)},
        {"labels": ("K=v",)},
        {"forwarder_image": "alpine/socat:latest"},
        {"forwarder_image": "--privileged"},
        {"subnet_pool": "10.0.0.0/8"},
        {"subnet_pool": "10.300.0.0/16"},
        {"image": "--privileged"},
        {"image": "--network=host"},
        {"image": "-x@sha256:" + "a" * 64},
        {"image": "name with space@" + DIGEST},
        {"image": "tars-sandbox:latest"},
        {"image": "tars-sandbox"},
        {"image": ""},
        {"image": "x@sha256:abc"},
    ],
    ids=lambda d: str(d),
)
def test_a_value_that_could_weaken_the_container_is_refused(bad):  # CORE-17
    values = {"image": GOOD, **bad}
    with pytest.raises(ValidationError):
        SandboxSettings(**values)


def test_an_unpinned_image_needs_the_explicit_switch():
    s = SandboxSettings(image="tars-sandbox:dev", allow_unpinned_image=True)
    assert s.image == "tars-sandbox:dev"
    with pytest.raises(ValidationError):
        SandboxSettings(image="--privileged", allow_unpinned_image=True)


@pytest.mark.parametrize("docker_bin", ["docker", "/usr/bin/docker"])
def test_accepted_docker_binaries(docker_bin):
    assert SandboxSettings(image=GOOD, docker_bin=docker_bin).docker_bin == docker_bin


def test_a_pinned_image_with_a_registry_is_accepted():
    SandboxSettings(image=f"registry.example:5000/team/tars-sandbox@{DIGEST}")
    SandboxSettings(image=f"registry.example/team/tars-sandbox:1.2@{DIGEST}")
