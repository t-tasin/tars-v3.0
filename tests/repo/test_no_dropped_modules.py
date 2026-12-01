from tests.repo import SRC, imports_any, python_files

BANNED = {
    "persona",
    "tone_gate",
    "debrief",
    "curation",
    "intent",
    "calendar_sync",
    "email_triage",
    "job_search",
    "journal",
    "voice",
    "langsmith",
    "litellm",
}


def _spellings(names: set[str]) -> set[str]:
    """Each name as a top-level module and as a module of any tars package."""
    packages = ("tars", "tars.core", "tars.agents")
    return names | {f"{pkg}.{name}" for name in names for pkg in packages}


def test_no_dropped_module_is_imported():  # CORE-05
    banned = _spellings(BANNED)
    assert not [p for p in python_files(SRC) if imports_any(p, banned)]


def test_the_check_flags_an_import_of_a_dropped_module(tmp_path):  # CORE-05
    offender = tmp_path / "offender.py"
    offender.write_text("from tars.agents.journal.agent import JournalAgent\n")

    assert imports_any(offender, _spellings(BANNED))
