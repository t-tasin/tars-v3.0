import ast
import re
from pathlib import Path

from tests.repo import SRC, python_files

BUS = SRC / "tars" / "core" / "bus.py"
RAW_INSERT = re.compile(r"insert\s+into\s+events\b|events_seq_seq", re.IGNORECASE)


def inserts_events(path: Path) -> bool:
    """True if the file builds an `events` row (ORM class call, insert(), or raw SQL)."""
    source = path.read_text()
    if RAW_INSERT.search(source):
        return True
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == "EventRow":
                return True
            if name == "insert" and any(
                isinstance(a, ast.Name) and a.id == "EventRow" for a in node.args
            ):
                return True
    return False


def test_only_the_bus_inserts_into_the_events_table():  # CORE-04
    offenders = [p for p in python_files(SRC) if p != BUS and inserts_events(p)]
    assert offenders == []
    assert inserts_events(BUS)


def test_the_check_flags_each_way_of_inserting_an_event(tmp_path):
    for body in (
        "row = EventRow(type='x')\n",
        "stmt = insert(EventRow)\n",
        "sql = 'INSERT INTO events (type) VALUES (1)'\n",
    ):
        offender = tmp_path / "offender.py"
        offender.write_text(body)
        assert inserts_events(offender), body
