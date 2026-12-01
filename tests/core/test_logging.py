import structlog

from tars.core.logging import configure_logging


def test_the_real_configuration_keeps_logger_caching_on():
    try:
        configure_logging()
        assert structlog.get_config()["cache_logger_on_first_use"] is True
    finally:
        configure_logging(cache_loggers=False)  # the tests' own configuration
