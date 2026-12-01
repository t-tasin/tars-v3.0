from tars.core.settings import ServiceSettings


def test_the_trace_exporter_is_disabled_unless_an_endpoint_is_configured(monkeypatch):
    monkeypatch.setenv("TARS_DATABASE_DSN", "postgresql://x")
    monkeypatch.delenv("TARS_OTLP_ENDPOINT", raising=False)

    assert ServiceSettings(_env_file=None).otlp_endpoint is None


def test_the_trace_exporter_endpoint_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("TARS_DATABASE_DSN", "postgresql://x")
    monkeypatch.setenv("TARS_OTLP_ENDPOINT", "http://127.0.0.1:4317")

    assert ServiceSettings(_env_file=None).otlp_endpoint == "http://127.0.0.1:4317"
