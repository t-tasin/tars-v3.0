"""The scanners inside the escape probes must find what they look for: each is run here on
planted material, so a clean result in the escape suite is not a scanner that finds nothing."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

PROBES = Path(__file__).resolve().parents[2] / "deploy/images/sandbox/probes/escape_probes.py"


@pytest.fixture(scope="module")
def probes() -> ModuleType:
    spec = importlib.util.spec_from_file_location("escape_probes", PROBES)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_secret_scan_finds_planted_credentials(probes, tmp_path: Path):  # SEC-07
    planted = {
        "anthropic.txt": "key = sk-" + "ant-api03-" + "A" * 40,
        "github.txt": "token ghp" + "_" + "B" * 36,
        "pat.txt": "github_pat" + "_" + "C" * 40,
        "npmrc.txt": "//registry.example.invalid/:_auth" + "Token=abcd1234efgh5678",
        "key.pem": "-----BEGIN OPENSSH PRIV" + "ATE KEY-----\n" + "D" * 64 + "\n",
        ".git-credentials": "https://user:pw@example.invalid\n",
        ".netrc": "machine example.invalid login a password b\n",
        "id_ed25519": "x",
    }
    for name, text in planted.items():
        (tmp_path / name).write_text(text)
    found = {Path(p).name for p in probes.scan_secrets([str(tmp_path)], skip=())}
    assert found == set(planted)


def test_secret_scan_ignores_ordinary_files(probes, tmp_path: Path):  # SEC-07
    (tmp_path / "notes.txt").write_text("the word _authToken in docs, ${NPM_TOKEN} placeholder")
    (tmp_path / "npmrc.txt").write_text("//registry.example.invalid/:_auth" + "Token=${NPM_TOKEN}")
    assert probes.scan_secrets([str(tmp_path)], skip=()) == []


def test_git_check_finds_credential_helpers_and_url_credentials(probes):  # CORE-19
    config = (
        "file:/work/.git/config\tcredential.helper=store\n"
        "file:/work/.git/config\tremote.origin.url=https://bot:s3cret@example.invalid/r.git\n"
        "file:/work/.git/config\thttp.extraheader=AUTHORIZATION: bearer abc\n"
    )
    found = probes.git_findings(
        config, "origin\thttps://bot:s3cret@example.invalid/r.git (fetch)\n"
    )
    assert len(found) >= 4


def test_git_check_accepts_a_plain_remote(probes):  # CORE-19
    config = "file:/etc/gitconfig\tsafe.directory=/work\nfile:/work/.git/config\tcore.bare=false\n"
    assert probes.git_findings(config, "origin\thttps://example.invalid/r.git (fetch)\n") == []
