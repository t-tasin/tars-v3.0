"""Shared constants and helpers for the repository-wide guard tests."""

import ast
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"

GITIGNORE_LINES = frozenset(
    line.strip()
    for line in (REPO / ".gitignore").read_text().splitlines()
    if line.strip() and not line.strip().startswith("#")
)

PROVIDER_SDK_MODULES = ("anthropic", "openai", "litellm")
GATEWAY_PROVIDER_PACKAGE = "tars.gateway.providers"


def python_files(root: Path) -> list[Path]:
    """All Python files under root, sorted."""
    return sorted(root.rglob("*.py"))


def module_of(path: Path, root: Path = SRC) -> str:
    """Dotted module name of a file under src/ (or under another source root)."""
    parts = path.relative_to(root).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def in_package(module: str, package: str) -> bool:
    """True if module is the package itself or one of its submodules."""
    return module == package or module.startswith(package + ".")


def provider_sdk_offenders(root: Path = SRC) -> list[Path]:
    """Files under root importing a provider SDK outside the gateway provider package."""
    return [
        p
        for p in python_files(root)
        if imports_any(p, PROVIDER_SDK_MODULES)
        and not in_package(module_of(p, root), GATEWAY_PROVIDER_PACKAGE)
    ]


def imports_any(path: Path, modules: Iterable[str]) -> bool:
    """True if the file imports any of the modules (or a submodule of one)."""
    wanted = tuple(modules)
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        if any(name == m or name.startswith(m + ".") for name in names for m in wanted):
            return True
    return False


def _tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    return [root / name for name in out.split("\0") if name]


def grep_tracked(
    pattern: str,
    allow: set[str] = frozenset(),
    allow_domains: set[str] = frozenset(),
    *,
    root: Path = REPO,
) -> list[str]:
    """Regex matches in git-tracked text files, as 'path: match' strings.

    A match is skipped if it equals an entry of allow, or if it ends with
    '@' or '.' followed by one of allow_domains.
    """
    regex = re.compile(pattern)
    hits: list[str] = []
    for path in _tracked_files(root):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        for match in regex.finditer(text):
            found = match.group(0)
            if found in allow:
                continue
            if any(found.lower().endswith(("@" + d, "." + d)) for d in allow_domains):
                continue
            hits.append(f"{path.relative_to(root)}: {found}")
    return hits


def files_containing(root: Path, needle: str) -> set[Path]:
    """Source and text files under root whose text contains the needle (not compiled files)."""
    found: set[Path] = set()
    for path in root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        try:
            if needle in path.read_text():
                found.add(path)
        except UnicodeDecodeError:
            continue
    return found
