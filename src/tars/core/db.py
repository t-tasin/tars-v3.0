"""Async SQLAlchemy engine and session factory (asyncpg driver)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Declarative base for every ORM class in tars.core.models."""


def alembic_config_path() -> Path:
    """The alembic config for the current layout.

    A source checkout keeps it at the repository root; an installed package ships it
    beside its migrations inside the package directory.
    """
    package_dir = Path(__file__).resolve().parents[1]
    for candidate in (package_dir.parents[1] / "alembic.ini", package_dir / "alembic.ini"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("alembic.ini not found for this installation layout")


def async_dsn(dsn: str) -> str:
    """Normalise a plain PostgreSQL DSN to the asyncpg driver form."""
    for prefix in ("postgresql://", "postgres://"):
        if dsn.startswith(prefix):
            return "postgresql+asyncpg://" + dsn[len(prefix) :]
    return dsn


class Database:
    """One engine and session factory bound to one DSN (and so to one database role)."""

    def __init__(self, dsn: str) -> None:
        self.engine: AsyncEngine = create_async_engine(async_dsn(dsn))
        self.sessionmaker: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine, expire_on_commit=False
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.sessionmaker() as session:
            yield session

    async def dispose(self) -> None:
        await self.engine.dispose()
