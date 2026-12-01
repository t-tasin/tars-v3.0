"""Alembic environment: runs migrations over asyncpg as the migrator role.

The DSN comes from the `sqlalchemy.url` option (tests set it) or, failing that, the
TARS_MIGRATOR_DSN environment variable.
"""

import asyncio
import os

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine

from tars.core.db import async_dsn

config = context.config


def _dsn() -> str:
    dsn = config.get_main_option("sqlalchemy.url") or os.environ.get("TARS_MIGRATOR_DSN")
    if not dsn:
        raise RuntimeError("set sqlalchemy.url or TARS_MIGRATOR_DSN to the migrator DSN")
    return async_dsn(dsn)


def _run(connection) -> None:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def _run_online() -> None:
    engine = create_async_engine(_dsn())
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_run)
    finally:
        await engine.dispose()


asyncio.run(_run_online())
