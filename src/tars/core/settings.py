"""Base settings shared by every service process."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    """Settings every process reads from its own environment file and TARS_* variables.

    Each service subclasses this and adds its own fields. The database DSN names the
    process's own database role, so a process can only do what that role may do.
    """

    model_config = SettingsConfigDict(env_file="/run/secrets/service.env", env_prefix="TARS_")

    database_dsn: SecretStr
    # Where finished trace spans are sent (OTLP/gRPC). Unset means spans are not exported.
    otlp_endpoint: str | None = None
