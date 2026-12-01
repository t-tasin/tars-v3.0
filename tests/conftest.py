import pytest

HOST_MARKERS = ("host", "host_muscle")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-host",
        action="store_true",
        default=False,
        help="run tests that need the real host (marked host or host_muscle)",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "host: needs the real host machine")
    config.addinivalue_line("markers", "host_muscle: needs the host's heavy compute")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-host"):
        return
    skip = pytest.mark.skip(reason="needs --run-host")
    for item in items:
        if any(item.get_closest_marker(m) for m in HOST_MARKERS):
            item.add_marker(skip)
