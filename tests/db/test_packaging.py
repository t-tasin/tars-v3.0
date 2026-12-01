import configparser
import subprocess
import zipfile
from pathlib import Path

import pytest

from tars.core.db import alembic_config_path
from tests.repo import REPO


def test_alembic_config_path_points_at_a_usable_config():
    path = alembic_config_path()
    assert path.is_file()
    parser = configparser.ConfigParser(defaults={"here": str(path.parent)})
    parser.read(path)
    assert Path(parser["alembic"]["script_location"]).is_dir()


def test_wheel_contains_migrations_and_config(tmp_path):
    try:
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(tmp_path), "--offline"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        pytest.skip(f"wheel cannot be built offline here: {type(exc).__name__}")
    (wheel,) = tmp_path.glob("*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    assert "tars/alembic.ini" in names
    assert "tars/migrations/env.py" in names
    for version in (REPO / "migrations" / "versions").iterdir():
        if version.is_file() and version.suffix == ".py":
            assert f"tars/migrations/versions/{version.name}" in names
