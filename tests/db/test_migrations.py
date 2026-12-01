import asyncpg

from tars.core import models
from tars.core.db import Base
from tests.db.helpers import EXPECTED_TABLES


async def _fetch(dsn: str, query: str) -> list[asyncpg.Record]:
    conn = await asyncpg.connect(dsn)
    try:
        return await conn.fetch(query)
    finally:
        await conn.close()


async def table_names(pg) -> set[str]:
    rows = await _fetch(
        pg.admin_dsn,
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'",
    )
    return {r["table_name"] for r in rows}


async def schema_snapshot(pg) -> dict[str, list[tuple]]:
    """Tables, columns, grants, policies, functions, indexes and constraints."""
    queries = {
        "columns": "SELECT table_name, column_name, data_type, is_nullable, column_default,"
        " numeric_precision, numeric_scale FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name <> 'alembic_version'"
        " ORDER BY table_name, column_name",
        "relations": "SELECT c.relname, c.relkind, c.relrowsecurity, c.relacl::text,"
        " pg_get_userbyid(c.relowner) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE n.nspname = 'public' AND c.relname NOT LIKE 'alembic_version%' ORDER BY c.relname",
        "column_grants": "SELECT c.relname, a.attname, a.attacl::text FROM pg_attribute a"
        " JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE n.nspname = 'public' AND a.attacl IS NOT NULL AND c.relname <> 'alembic_version'"
        " ORDER BY c.relname, a.attname",
        "policies": "SELECT tablename, policyname, cmd, roles::text, qual, with_check"
        " FROM pg_policies WHERE schemaname = 'public' ORDER BY tablename, policyname",
        "functions": "SELECT p.proname, p.prosecdef, p.proacl::text, pg_get_userbyid(p.proowner),"
        " p.proconfig::text, md5(p.prosrc) FROM pg_proc p JOIN pg_namespace n"
        " ON n.oid = p.pronamespace WHERE n.nspname = 'public' ORDER BY p.proname",
        "database_acl": "SELECT datacl::text FROM pg_database WHERE datname = current_database()",
        "indexes": "SELECT tablename, indexname, indexdef FROM pg_indexes"
        " WHERE schemaname = 'public' AND tablename <> 'alembic_version' ORDER BY indexname",
        "constraints": "SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid)"
        " FROM pg_constraint WHERE connamespace = 'public'::regnamespace"
        " AND conrelid::regclass::text <> 'alembic_version' ORDER BY conname",
    }
    return {
        name: [tuple(r) for r in await _fetch(pg.admin_dsn, query)]
        for name, query in queries.items()
    }


async def test_fresh_database_from_migrations_has_every_table(migrated_db):  # CORE-02
    assert await table_names(migrated_db) >= EXPECTED_TABLES


async def test_downgrade_then_upgrade_is_clean(scratch_db):
    scratch_db.alembic("upgrade", "head")
    migrated_db = scratch_db
    before = await schema_snapshot(migrated_db)
    assert before["database_acl"] != [(None,)]
    assert before["policies"] and before["functions"] and before["column_grants"]
    migrated_db.alembic("downgrade", "base")
    assert EXPECTED_TABLES.isdisjoint(await table_names(migrated_db))
    migrated_db.alembic("upgrade", "head")
    assert await schema_snapshot(migrated_db) == before


async def test_orm_models_match_the_migrated_columns(migrated_db):
    rows = await _fetch(
        migrated_db.admin_dsn,
        "SELECT table_name, column_name FROM information_schema.columns"
        " WHERE table_schema = 'public'",
    )
    actual: dict[str, set[str]] = {}
    for r in rows:
        actual.setdefault(r["table_name"], set()).add(r["column_name"])
    assert models.ALL_ROWS  # every ORM class is registered
    assert {t.name for t in Base.metadata.sorted_tables} == EXPECTED_TABLES
    for table in Base.metadata.sorted_tables:
        assert {c.name for c in table.columns} == actual[table.name], table.name
