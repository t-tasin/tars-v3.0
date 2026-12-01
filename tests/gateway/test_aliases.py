from pathlib import Path

import pytest
import yaml

from tars.gateway.config import (
    AliasConfigError,
    AliasTable,
    AliasUnknown,
    ServerToolNotAllowed,
    load_alias_table,
)

REPO = Path(__file__).resolve().parents[2]
ALIASES = REPO / "config/model_aliases.yaml"
ENV = {
    "TARS_LOCAL_FAST_MODEL": "fast-model-file",
    "TARS_LOCAL_FAST_URL": "http://fast.invalid:8080/v1",
    "TARS_LOCAL_EMBED_MODEL": "embed-model-file",
    "TARS_LOCAL_EMBED_URL": "http://embed.invalid:8081/v1",
}


def write_aliases(tmp_path: Path, aliases: dict) -> Path:
    path = tmp_path / "aliases.yaml"
    path.write_text(yaml.safe_dump({"version": "fake-1", "aliases": aliases}))
    return path


def anthropic_alias(**extra) -> dict:
    return {"provider": "anthropic", "model": "some-model", "paid": True, **extra}


def test_alias_resolution_and_env_substitution(monkeypatch):  # CORE-07
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    table = load_alias_table(ALIASES)
    local = table.resolve("triage-local")
    assert (local.provider, local.model, local.base_url) == (
        "llamacpp",
        "fast-model-file",
        "http://fast.invalid:8080/v1",
    )
    assert local.paid is False and local.enabled is True
    embed = table.resolve("embed")
    assert (embed.model, embed.base_url) == ("embed-model-file", "http://embed.invalid:8081/v1")
    assert table.resolve("fix-cheap").model == "claude-haiku-5-5"
    assert table.version == "2026-11-30.1"


def test_committed_alias_table_matches_the_agreed_set():
    table = load_alias_table(ALIASES, env=ENV)
    assert set(table.targets) == {
        "triage-local",
        "embed",
        "rerank",
        "fix-cheap",
        "fix-strong",
        "analyst",
        "reviewer",
    }
    models = {a: table.resolve(a).model for a in ("fix-cheap", "fix-strong", "analyst", "reviewer")}
    assert models == {
        "fix-cheap": "claude-haiku-5-5",
        "fix-strong": "claude-sonnet-5-5",
        "analyst": "claude-sonnet-5-5",
        "reviewer": "claude-sonnet-5-5",
    }
    anthropic = {a for a, t in table.targets.items() if t.provider == "anthropic"}
    assert all(table.targets[a].paid for a in anthropic)
    assert {a for a in anthropic if table.targets[a].passthrough_allowed} == {
        "fix-cheap",
        "fix-strong",
    }
    assert not any(t.paid for t in table.targets.values() if t.provider == "llamacpp")
    assert table.resolve("rerank").enabled is False
    assert all(t.enabled for a, t in table.targets.items() if a != "rerank")


def test_unknown_alias_raises():
    table = load_alias_table(ALIASES, env=ENV)
    with pytest.raises(AliasUnknown):
        table.resolve("no-such-alias")
    assert isinstance(table, AliasTable)


def test_missing_environment_value_for_an_enabled_alias_is_an_error():
    with pytest.raises(AliasConfigError, match="TARS_LOCAL_FAST_MODEL"):
        load_alias_table(ALIASES, env={})


def test_disabled_alias_does_not_need_its_environment_value():
    table = load_alias_table(ALIASES, env=ENV)
    assert table.resolve("rerank").model.startswith("${")


def test_alias_params_with_server_tools_rejected(tmp_path):
    tools = {"tools": [{"type": "web_search_20260209", "name": "web_search"}]}
    with pytest.raises(ServerToolNotAllowed):
        load_alias_table(write_aliases(tmp_path, {"a": anthropic_alias(params=tools)}))


def test_alias_params_with_mcp_servers_rejected(tmp_path):
    params = {"mcp_servers": [{"name": "x"}]}
    with pytest.raises(ServerToolNotAllowed):
        load_alias_table(write_aliases(tmp_path, {"a": anthropic_alias(params=params)}))


def test_ordinary_params_are_kept(tmp_path):
    table = load_alias_table(
        write_aliases(tmp_path, {"a": anthropic_alias(params={"temperature": 0})})
    )
    assert table.resolve("a").params == {"temperature": 0}


@pytest.mark.parametrize(
    "alias",
    [
        {"provider": "nobody", "model": "m"},
        {"provider": "fake", "model": "m", "surprise": 1},
        {"provider": "fake"},
    ],
)
def test_malformed_alias_is_rejected(tmp_path, alias):
    with pytest.raises(AliasConfigError):
        load_alias_table(write_aliases(tmp_path, {"a": alias}))


def test_aliases_name_no_local_model_literal():
    raw = yaml.safe_load(ALIASES.read_text())["aliases"]
    local = [a for a in raw.values() if a["provider"] == "llamacpp"]
    assert local
    assert all(a["model"].startswith("${") for a in local)
    assert all(a["base_url"].startswith("${") for a in local)
