from tests.repo import SRC

COMPONENTS = [
    "core",
    "agents",
    "tracing",
    "gateway",
    "ledger",
    "creditmon",
    "notifier",
    "grounding",
    "evals",
    "readapi",
    "control",
    "clients/cli",
    "clients/telegram",
    "sandbox",
    "ops",
]


def test_every_component_has_readme_with_events_sections():  # CORE-01
    for c in COMPONENTS:
        text = (SRC / "tars" / c / "README.md").read_text()
        assert "## Purpose" in text
        assert "## Events in" in text and "## Events out" in text
