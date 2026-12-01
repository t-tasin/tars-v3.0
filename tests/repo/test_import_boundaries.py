from tests.repo import SRC, provider_sdk_offenders


def test_only_gateway_providers_import_provider_sdks():  # CORE-06
    assert provider_sdk_offenders(SRC) == []
