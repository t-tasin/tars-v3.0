"""Settings are checked where they are used, a container that cannot be removed fails the
attempt, and the orphan sweep never acts on a listing it did not read in full."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from tars.sandbox import runner
from tars.sandbox.runner import (
    SandboxEnvironmentError,
    docker_attempt_argv,
    docker_forwarder_args,
    docker_network_args,
    docker_run_args,
    reap_orphans,
    run_attempt,
)
from tars.sandbox.settings import SandboxSettings
from tests.sandbox.conftest import FakeDocker

TOKEN = "tars_rt_0123456789abcdef"
IMAGE = "tars-sandbox:test"
BAD = {"network": "host", "tmp_size": "1m,exec,dev"}


def _good() -> SandboxSettings:
    return SandboxSettings(image=IMAGE, allow_unpinned_image=True)


def _bad_copy() -> SandboxSettings:
    return _good().model_copy(update=BAD)


def _bad_constructed() -> SandboxSettings:
    return SandboxSettings.model_construct(**{**_good().model_dump(), **BAD})


@pytest.mark.parametrize("make", [_bad_copy, _bad_constructed], ids=["copy", "construct"])
class TestSettingsAreCheckedAtUse:  # CORE-17
    def test_run_args(self, tmp_path: Path, make):
        with pytest.raises(ValidationError):
            docker_run_args(make(), name="tars-sbx-x", work_dir=tmp_path, run_token=TOKEN)

    def test_attempt_argv(self, tmp_path: Path, make):
        with pytest.raises(ValidationError):
            docker_attempt_argv(
                make(), name="tars-sbx-x", work_dir=tmp_path, run_token=TOKEN, command=["true"]
            )

    def test_forwarder_args(self, make):
        with pytest.raises(ValidationError):
            docker_forwarder_args(make(), name="tars-fwd-x")

    def test_network_args(self, make):
        with pytest.raises(ValidationError):
            docker_network_args(make(), name="n", subnet="10.89.1.16/28", ip_range="10.89.1.24/29")

    async def test_run_attempt(self, tmp_repo: Path, fake_docker: FakeDocker, make):
        bad = fake_docker.settings.model_copy(update=BAD)
        with pytest.raises(ValidationError):
            await run_attempt(bad, run_token=TOKEN, repo_dir=tmp_repo, command=["true"])
        assert fake_docker.calls() == []

    async def test_reap_orphans(self, fake_docker: FakeDocker, make):
        bad = fake_docker.settings.model_copy(update={"labels": ("tars.sandbox.created=1",)})
        with pytest.raises(ValidationError):
            await reap_orphans(bad, timedelta(hours=1))
        assert fake_docker.calls() == []


def test_a_valid_copy_still_works(tmp_path: Path):
    ok = _good().model_copy(update={"network": "tars-net-abc"})
    args = docker_run_args(ok, name="tars-sbx-x", work_dir=tmp_path, run_token=TOKEN)
    assert "tars-net-abc" in args


# ---- labels and subnet pool ----


@pytest.mark.parametrize(
    "label", ["tars.sandbox=attempt", "tars.sandbox.created=0", "tars.sandbox.anything=x"]
)
def test_a_caller_label_cannot_take_a_reserved_key(label: str):  # CORE-17
    with pytest.raises(ValidationError, match="reserved"):
        SandboxSettings(image=IMAGE, allow_unpinned_image=True, labels=(label,))


def test_other_labels_are_fine():
    s = SandboxSettings(image=IMAGE, allow_unpinned_image=True, labels=("tars.test=escape",))
    assert s.labels == ("tars.test=escape",)


@pytest.mark.parametrize(
    "pool",
    [
        "0.0.0.0/16",
        "127.0.0.0/16",
        "169.254.0.0/16",
        "224.0.0.0/16",
        "239.1.0.0/16",
        "100.64.0.0/16",
        "100.100.0.0/16",
        "100.127.0.0/16",
        "8.8.0.0/16",
        "192.0.0.0/16",
        "255.255.0.0/16",
    ],
)
def test_a_subnet_pool_must_be_private_and_not_special(pool: str):  # CORE-17
    with pytest.raises(ValidationError):
        SandboxSettings(image=IMAGE, allow_unpinned_image=True, subnet_pool=pool)


@pytest.mark.parametrize("pool", ["10.89.0.0/16", "10.0.0.0/16", "172.16.0.0/16", "192.168.0.0/16"])
def test_private_pools_are_accepted(pool: str):
    assert SandboxSettings(image=IMAGE, allow_unpinned_image=True, subnet_pool=pool)


# ---- removing the containers ----


async def test_a_container_that_cannot_be_removed_fails_the_attempt(
    tmp_repo: Path, fake_docker: FakeDocker
):  # CORE-17
    fake_docker.removals_fail()
    with pytest.raises(SandboxEnvironmentError, match="could not be removed"):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )
    calls = fake_docker.calls()
    name = fake_docker.attempt_call()[fake_docker.attempt_call().index("--name") + 1]
    assert ["rm", "-f", name] in calls
    # cleanup went on after the failure: the network was still removed
    assert any(c[:2] == ["network", "rm"] for c in calls)


async def test_a_container_that_is_already_gone_is_not_an_error(
    tmp_repo: Path, fake_docker: FakeDocker
):
    fake_docker.removals_find_nothing()
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert result.exit_code == 0


async def test_the_result_is_not_read_when_removal_failed(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    fake_docker.removals_fail()
    taken: list[bool] = []
    real = runner.snapshot

    def spy(*a, **k):
        taken.append(k["learn"])
        return real(*a, **k)

    monkeypatch.setattr(runner, "snapshot", spy)
    with pytest.raises(SandboxEnvironmentError):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )
    assert taken == [True]  # the baseline only, never the after-snapshot


async def test_a_client_that_does_not_exit_after_kill_is_a_typed_error(
    tmp_repo: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(runner, "KILL_WAIT_S", 0.05)
    fake_docker.hang()
    fake_docker.ignore_kill()
    s = fake_docker.settings.model_copy(update={"wall_clock_s": 1})
    with pytest.raises(SandboxEnvironmentError, match="did not exit"):
        await run_attempt(s, run_token=TOKEN, repo_dir=tmp_repo, command=["sleep", "99"])


# ---- the orphan sweep ----

OLD, YOUNG = "1000000000", "2000000000"
NOW = 2_000_000_100.0


def _line(ident: str, created: str) -> str:
    return f"{ident}\t{created}\n"


async def test_reap_removes_old_containers_networks_and_volumes(fake_docker: FakeDocker):
    fake_docker.listing("ps", _line("aaaaaaaaaaaa", OLD) + _line("bbbbbbbbbbbb", YOUNG))
    fake_docker.listing("network", _line("cccccccccccc", OLD) + _line("dddddddddddd", YOUNG))
    fake_docker.listing("volume", _line("tars_vol_old", OLD) + _line("tars_vol_new", YOUNG))
    removed = await reap_orphans(fake_docker.settings, timedelta(hours=1), now=NOW)
    assert sorted(removed) == ["aaaaaaaaaaaa", "cccccccccccc", "tars_vol_old"]
    calls = fake_docker.calls()
    assert ["rm", "-f", "aaaaaaaaaaaa"] in calls
    assert ["network", "rm", "cccccccccccc"] in calls
    assert ["volume", "rm", "tars_vol_old"] in calls


async def test_volumes_are_listed_by_name_not_id(fake_docker: FakeDocker):
    await reap_orphans(fake_docker.settings, timedelta(hours=1), now=NOW)
    volume = next(c for c in fake_docker.calls() if c[:2] == ["volume", "ls"])
    fmt = volume[volume.index("--format") + 1]
    assert "{{.Name}}" in fmt and "{{.ID}}" not in fmt
    ps = next(c for c in fake_docker.calls() if c[0] == "ps")
    assert "{{.ID}}" in ps[ps.index("--format") + 1]


async def test_a_listing_cut_short_makes_the_sweep_do_nothing_and_say_so(
    fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
):  # CORE-17
    monkeypatch.setattr(runner, "MAX_LISTING_BYTES", 100)
    # the last line is cut inside its timestamp: "…\t20" looks ancient
    lines = "".join(_line(f"{i:012x}", YOUNG) for i in range(20))
    fake_docker.listing("ps", lines)
    with pytest.raises(SandboxEnvironmentError, match="too long"):
        await reap_orphans(fake_docker.settings, timedelta(hours=1), now=NOW)
    assert not any(c[0] == "rm" for c in fake_docker.calls())


async def test_a_large_but_complete_listing_is_read_in_full(fake_docker: FakeDocker):
    lines = "".join(_line(f"{i:012x}", OLD if i == 399 else YOUNG) for i in range(400))
    fake_docker.listing("ps", lines)
    removed = await reap_orphans(fake_docker.settings, timedelta(hours=1), now=NOW)
    assert removed == [f"{399:012x}"]


async def test_a_line_that_is_not_an_id_and_a_timestamp_is_ignored(fake_docker: FakeDocker):
    fake_docker.listing("ps", "not-an-id\t1\nabcdef123456\t\nabcdef123457\t12x\n")
    assert await reap_orphans(fake_docker.settings, timedelta(hours=1), now=NOW) == []


# ---- the container engine: Docker Engine 25.0.5 or newer, nothing else ----


def _server(version: str, name: str = "Engine") -> str:
    return json.dumps({"Version": version, "Components": [{"Name": name, "Version": version}]})


def _raw(server: object) -> str:
    return json.dumps(server)


REFUSED_ENGINES = {
    "24.0.9": _server("24.0.9"),  # forwards DNS from internal networks
    "25.0.4": _server("25.0.4"),
    "23.0.11": _server("23.0.11"),  # fixed on its own line, refused anyway: one floor
    "3.0.0": _server("3.0.0"),
    "26.0.0-rc2": _server("26.0.0-rc2"),  # a release candidate of an affected line
    "25.0.5-RC1": _server("25.0.5-RC1"),  # any suffix after a hyphen, in any letter case
    "26.0.0-dev": _server("26.0.0-dev"),
    "26.0.0-preview": _server("26.0.0-preview"),
    "26.0.0-tp1": _server("26.0.0-tp1"),
    "distribution build": _server("26.1.3-0ubuntu1~24.04.1"),
    "old with build metadata": _server("20.10.24+dfsg1"),  # Debian bookworm's own package
    "empty build metadata": _server("25.0.5+"),
    "build metadata with a hyphen": _server("25.0.5+dfsg-1"),
    "build metadata with an underscore": _server("25.0.5+dfsg_1"),
    "build metadata then a pre-release": _server("25.0.5+b1-rc1"),
    "two plus signs": _server("25.0.5++1"),
    "fullwidth digits": _server("\uff12\uff15.0.5"),
    "v prefix": _server("v25.0.5"),
    "two parts": _server("25.0"),
    "four parts": _server("25.0.5.1"),
    "leading zero": _server("025.0.5"),
    "huge major": _server("9" * 5000 + ".0.0"),
    "five-digit part": _server("25.0.10000"),
    "space": _server("25.0.5 "),
    "podman api": _server("99.0.0", name="Podman Engine"),
    "no components": _raw({"Version": "29.4.2"}),
    "components true": _raw({"Components": True}),
    "components number": _raw({"Components": 7}),
    "components string": _raw({"Components": "Engine"}),
    "component not a mapping": _raw({"Components": [["Engine", "29.4.2"]]}),
    "version a number": _raw({"Components": [{"Name": "Engine", "Version": 29}]}),
    "version missing": _raw({"Components": [{"Name": "Engine"}]}),
    "server a list": _raw([]),
    "null": "null",  # `podman version` without a remote server
    "not json": "not json",
    "empty": "",
    "unclosed nesting": '{"Components": ' + "[" * 60_000,
    "deep nesting": '{"Components": ' + "[" * 30_000 + "]" * 30_000 + "}",
}


@pytest.mark.parametrize("reported", REFUSED_ENGINES.values(), ids=REFUSED_ENGINES.keys())
async def test_an_engine_that_is_old_or_not_docker_is_refused_before_anything_is_created(
    tmp_repo: Path, fake_docker: FakeDocker, reported: str
):  # CORE-17
    fake_docker.reports_version(reported)
    with pytest.raises(SandboxEnvironmentError, match="Docker Engine 25.0.5"):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )
    assert [c[0] for c in fake_docker.calls()] == ["version"]


@pytest.mark.parametrize(
    "version",
    ["25.0.5", "25.0.10", "26.1.0", "29.4.2", "100.0.0", "26.1.5+dfsg1", "25.0.5+b1.2"],
)
async def test_a_current_docker_engine_is_accepted(
    tmp_repo: Path, fake_docker: FakeDocker, version: str
):  # CORE-17
    fake_docker.reports_version(_server(version))
    result = await run_attempt(
        fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
    )
    assert result.exit_code == 0


async def test_an_engine_that_cannot_be_asked_is_refused(tmp_repo: Path, fake_docker: FakeDocker):
    fake_docker.version_fails()
    with pytest.raises(SandboxEnvironmentError, match="Docker Engine 25.0.5"):
        await run_attempt(
            fake_docker.settings, run_token=TOKEN, repo_dir=tmp_repo, command=["true"]
        )
