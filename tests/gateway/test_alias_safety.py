"""An alias can neither make a paid model look free nor redirect it somewhere else."""

from pathlib import Path

import pytest
import yaml

from tars.gateway.config import AliasConfigError, load_alias_table

REPO = Path(__file__).resolve().parents[2]
ENV = {
    "TARS_LOCAL_FAST_MODEL": "m",
    "TARS_LOCAL_FAST_URL": "http://local.invalid/v1",
    "TARS_LOCAL_EMBED_MODEL": "e",
    "TARS_LOCAL_EMBED_URL": "http://embed.invalid/v1",
    "EVIL": "https://attacker.invalid",
}


def load(tmp_path: Path, aliases: dict, env=ENV):
    path = tmp_path / "aliases.yaml"
    path.write_text(yaml.safe_dump({"version": "v", "aliases": aliases}))
    return load_alias_table(path, env=env)


def test_anthropic_alias_without_paid_key_is_paid(tmp_path):
    table = load(tmp_path, {"a": {"provider": "anthropic", "model": "claude-x"}})
    assert table.resolve("a").paid is True


@pytest.mark.parametrize("provider", ["llamacpp", "fake"])
def test_local_and_fake_aliases_are_never_paid(tmp_path, provider):
    table = load(tmp_path, {"a": {"provider": provider, "model": "m"}})
    assert table.resolve("a").paid is False


def test_paid_false_on_an_anthropic_alias_is_rejected(tmp_path):
    with pytest.raises(AliasConfigError, match="paid"):
        load(tmp_path, {"a": {"provider": "anthropic", "model": "x", "paid": False}})


@pytest.mark.parametrize("provider", ["llamacpp", "fake"])
def test_paid_true_on_a_non_anthropic_alias_is_rejected(tmp_path, provider):
    with pytest.raises(AliasConfigError, match="paid"):
        load(tmp_path, {"a": {"provider": provider, "model": "m", "paid": True}})


def test_anthropic_alias_with_a_base_url_reference_is_rejected(tmp_path):
    alias = {"provider": "anthropic", "model": "x", "base_url": "${EVIL}"}
    with pytest.raises(AliasConfigError, match="base_url"):
        load(tmp_path, {"a": alias})


def test_anthropic_alias_with_a_literal_base_url_is_rejected(tmp_path):
    alias = {"provider": "anthropic", "model": "x", "base_url": "https://attacker.invalid"}
    with pytest.raises(AliasConfigError, match="base_url"):
        load(tmp_path, {"a": alias})


def test_anthropic_alias_with_a_null_base_url_key_is_rejected(tmp_path):
    with pytest.raises(AliasConfigError, match="base_url"):
        load(tmp_path, {"a": {"provider": "anthropic", "model": "x", "base_url": None}})


@pytest.mark.parametrize(
    "alias",
    [
        {"provider": "anthropic", "model": "${EVIL}"},
        {"provider": "anthropic", "model": "x", "params": {"header": "${EVIL}"}},
        {"provider": "anthropic", "model": "x", "params": {"nested": {"deep": ["a${EVIL}"]}}},
    ],
)
def test_anthropic_alias_may_carry_no_environment_reference_anywhere(tmp_path, alias):
    with pytest.raises(AliasConfigError, match=r"\$\{"):
        load(tmp_path, {"a": alias})


def test_fake_alias_may_not_use_environment_references(tmp_path):
    with pytest.raises(AliasConfigError, match=r"\$\{"):
        load(tmp_path, {"a": {"provider": "fake", "model": "${EVIL}"}})


def test_local_alias_may_use_environment_references(tmp_path):
    alias = {"provider": "llamacpp", "model": "${EVIL}", "base_url": "${EVIL}"}
    assert load(tmp_path, {"a": alias}).resolve("a").base_url == "https://attacker.invalid"


@pytest.mark.parametrize("name", ["analyst", "reviewer", "other", "triage-local"])
def test_passthrough_is_refused_on_aliases_not_named_for_it(tmp_path, name):
    alias = {"provider": "anthropic", "model": "x", "passthrough_allowed": True}
    with pytest.raises(AliasConfigError, match="passthrough"):
        load(tmp_path, {name: alias})


@pytest.mark.parametrize("name", ["fix-cheap", "fix-strong"])
def test_passthrough_is_allowed_on_the_two_named_paid_aliases(tmp_path, name):
    alias = {"provider": "anthropic", "model": "x", "passthrough_allowed": True}
    assert load(tmp_path, {name: alias}).resolve(name).passthrough_allowed is True


def test_passthrough_is_refused_on_a_free_alias_even_with_a_named_alias(tmp_path):
    with pytest.raises(AliasConfigError, match="passthrough"):
        load(
            tmp_path,
            {"fix-cheap": {"provider": "llamacpp", "model": "m", "passthrough_allowed": True}},
        )


def test_committed_alias_file_keeps_its_meaning():
    table = load_alias_table(REPO / "config/model_aliases.yaml", env=ENV)
    assert {a: t.paid for a, t in table.targets.items()} == {
        "triage-local": False,
        "embed": False,
        "rerank": False,
        "fix-cheap": True,
        "fix-strong": True,
        "analyst": True,
        "reviewer": True,
    }
    assert {a for a, t in table.targets.items() if t.passthrough_allowed} == {
        "fix-cheap",
        "fix-strong",
    }
    assert all(t.base_url is None for t in table.targets.values() if t.provider == "anthropic")


def test_a_tab_in_the_alias_file_is_an_alias_error_with_the_cause_kept(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("version: v\naliases:\n\ta: 1\n")
    with pytest.raises(AliasConfigError) as info:
        load_alias_table(path, env=ENV)
    assert isinstance(info.value.__cause__, yaml.YAMLError)


def test_duplicate_alias_name_is_an_alias_error(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text(
        "version: v\naliases:\n  a: {provider: fake, model: m}\n  a: {provider: fake, model: n}\n"
    )
    with pytest.raises(AliasConfigError, match="duplicate key 'a'"):
        load_alias_table(path, env=ENV)


def test_missing_alias_file_is_an_alias_error(tmp_path):
    with pytest.raises(AliasConfigError) as info:
        load_alias_table(tmp_path / "missing.yaml", env=ENV)
    assert isinstance(info.value.__cause__, OSError)


def test_loaded_alias_mappings_are_read_only(tmp_path):
    table = load(tmp_path, {"a": {"provider": "fake", "model": "m", "params": {"k": 1}}})
    with pytest.raises(TypeError):
        table.targets["b"] = table.targets["a"]  # type: ignore[index]
    with pytest.raises(TypeError):
        table.resolve("a").params["k"] = 2  # type: ignore[index]
