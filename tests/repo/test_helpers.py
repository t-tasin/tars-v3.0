import subprocess
from pathlib import Path

from tests.repo import (
    SRC,
    files_containing,
    grep_tracked,
    imports_any,
    in_package,
    module_of,
    provider_sdk_offenders,
)

# Built at runtime so the repository-wide email guard does not see a literal address.
BAD = "bob" + "@" + "corp.test"
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
SDKS = ("anthropic", "openai", "litellm")


def _py(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "m.py"
    path.write_text(source)
    return path


def test_imports_any_detects_plain_import(tmp_path):
    assert imports_any(_py(tmp_path, "import anthropic\n"), SDKS)


def test_imports_any_detects_from_import_of_submodule(tmp_path):
    assert imports_any(_py(tmp_path, "from openai.types import X\n"), SDKS)


def test_imports_any_detects_dotted_import(tmp_path):
    assert imports_any(_py(tmp_path, "import anthropic.types\n"), SDKS)


def test_imports_any_ignores_similar_name(tmp_path):
    assert not imports_any(_py(tmp_path, "import anthropicx\n"), SDKS)


def test_imports_any_ignores_relative_import(tmp_path):
    assert not imports_any(_py(tmp_path, "from . import anthropic\n"), SDKS)


def test_imports_any_false_without_imports(tmp_path):
    assert not imports_any(_py(tmp_path, "x = 1\n"), SDKS)


def test_module_of_maps_file_and_package():
    assert module_of(SRC / "tars" / "gateway" / "client.py") == "tars.gateway.client"
    assert module_of(SRC / "tars" / "gateway" / "__init__.py") == "tars.gateway"


def test_files_containing_finds_only_matching_file(tmp_path):
    (tmp_path / "a.txt").write_text("has needle here")
    (tmp_path / "b.txt").write_text("nothing")
    assert files_containing(tmp_path, "needle") == {tmp_path / "a.txt"}


def _git_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def _tracked(root: Path, name: str, text: str) -> None:
    (root / name).write_text(text)
    subprocess.run(["git", "add", name], cwd=root, check=True)


def test_grep_tracked_reports_disallowed_address(tmp_path):
    root = _git_repo(tmp_path)
    _tracked(root, "a.txt", f"mail {BAD} now")
    assert grep_tracked(EMAIL, root=root) == [f"a.txt: {BAD}"]


def test_grep_tracked_skips_allowed_address(tmp_path):
    root = _git_repo(tmp_path)
    _tracked(root, "a.txt", "noreply@anthropic.com")
    assert grep_tracked(EMAIL, allow={"noreply@anthropic.com"}, root=root) == []


def test_grep_tracked_skips_allowed_domain(tmp_path):
    root = _git_repo(tmp_path)
    _tracked(root, "a.txt", "bob" + "@" + "example.com")
    assert grep_tracked(EMAIL, allow_domains={"example.com"}, root=root) == []


def test_grep_tracked_ignores_untracked_file(tmp_path):
    root = _git_repo(tmp_path)
    (root / "u.txt").write_text(BAD)
    assert grep_tracked(EMAIL, root=root) == []


def test_in_package_exact_package():
    assert in_package("tars.gateway.providers", "tars.gateway.providers")


def test_in_package_submodule():
    assert in_package("tars.gateway.providers.base", "tars.gateway.providers")


def test_in_package_rejects_sibling_with_shared_prefix():
    assert not in_package("tars.gateway.providers_extra", "tars.gateway.providers")


def test_in_package_rejects_parent_package():
    assert not in_package("tars.gateway", "tars.gateway.providers")


def test_guard_flags_sdk_import_in_sibling_named_module(tmp_path):
    sibling = tmp_path / "tars" / "gateway" / "providers_extra.py"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("import anthropic\n")
    inside = tmp_path / "tars" / "gateway" / "providers" / "ok.py"
    inside.parent.mkdir(parents=True)
    inside.write_text("import anthropic\n")
    assert provider_sdk_offenders(tmp_path) == [sibling]


def test_files_containing_skips_compiled_and_cache_files(tmp_path):
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "a.cpython-312.pyc").write_text("has needle here")
    (tmp_path / "b.pyc").write_text("has needle here")
    (tmp_path / "c.py").write_text("has needle here")
    assert files_containing(tmp_path, "needle") == {tmp_path / "c.py"}
