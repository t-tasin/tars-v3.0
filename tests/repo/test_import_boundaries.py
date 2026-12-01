from tests.repo import (
    GATEWAY_PROVIDER_PACKAGE,
    PROVIDER_SDK_MODULES,
    SRC,
    imports_any,
    module_of,
    python_files,
)


def test_only_gateway_providers_import_provider_sdks():  # CORE-06
    offenders = [
        p
        for p in python_files(SRC)
        if imports_any(p, PROVIDER_SDK_MODULES)
        and not module_of(p).startswith(GATEWAY_PROVIDER_PACKAGE)
    ]
    assert offenders == []
