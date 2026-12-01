from decimal import Decimal

import asyncpg
import pytest

from tests.db.helpers import (
    ALL_ROLES,
    T0,
    T1,
    InsufficientPrivilege,
    dt,
    execute,
)

SERVICE_ROLES = [r for r in ALL_ROLES if r not in ("tars_migrator", "tars_phoenix")]


@pytest.mark.parametrize("role", SERVICE_ROLES)
async def test_service_roles_connect_but_cannot_create_temp_tables(role, db_as):  # SEC-04
    assert await execute(db_as(role), "SELECT 1") == [(1,)]
    with pytest.raises(InsufficientPrivilege):
        await execute(db_as(role), "CREATE TEMP TABLE budget_config (credit_usd numeric)")


@pytest.mark.parametrize("role", [*SERVICE_ROLES, "tars_phoenix"])
async def test_no_service_role_can_create_tables_in_public(role, migrated_db):  # SEC-04
    conn = await asyncpg.connect(migrated_db.admin_dsn)
    try:
        await conn.execute(f"SET ROLE {role}")
        with pytest.raises(InsufficientPrivilege):
            await conn.execute("CREATE TABLE public.x (id int)")
    finally:
        await conn.close()


async def test_phoenix_cannot_connect_to_the_core_database(migrated_db):  # SEC-04
    with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
        await asyncpg.connect(migrated_db.role_dsn("tars_phoenix"))


async def test_cycle_function_ignores_a_temp_table_shadowing_budget_config(migrated_db):
    await _seed(migrated_db)
    conn = await asyncpg.connect(migrated_db.role_dsn("tars_migrator"))
    try:
        await conn.execute("CREATE TEMP TABLE budget_config (LIKE public.budget_config)")
        await conn.execute(
            "INSERT INTO pg_temp.budget_config(version, credit_usd, hard_stop_margin_usd, lines,"
            " agent_caps, thresholds, cycle_start_day, applied_at)"
            " VALUES ('evil', 999999, 0, '{}', '{}', '[]', 5, now() + interval '1 day')"
        )
        await conn.execute("SELECT tars_ensure_cycle_at($1)", dt("2031-04-06T00:00Z"))
        row = await conn.fetchrow(
            "SELECT credit_usd, hard_stop_usd FROM public.budget_cycles WHERE NOT confirmed"
        )
    finally:
        await conn.close()
    assert (row["credit_usd"], row["hard_stop_usd"]) == (Decimal(100), Decimal(95))


async def test_cycle_function_ignores_a_temp_table_shadowing_budget_cycles(migrated_db):
    await _seed(migrated_db)
    conn = await asyncpg.connect(migrated_db.role_dsn("tars_migrator"))
    try:
        await conn.execute("CREATE TEMP TABLE budget_cycles (LIKE public.budget_cycles)")
        charging = await conn.fetchval("SELECT tars_ensure_cycle_at($1)", dt("2031-03-10T00:00Z"))
        in_temp = await conn.fetchval("SELECT count(*) FROM pg_temp.budget_cycles")
    finally:
        await conn.close()
    assert charging == T0
    assert in_temp == 0


async def _seed(pg) -> None:
    conn = await asyncpg.connect(pg.role_dsn("tars_migrator"))
    try:
        await conn.execute(
            "INSERT INTO public.budget_config(version, credit_usd, hard_stop_margin_usd, lines,"
            " agent_caps, thresholds, cycle_start_day) VALUES ('v1', 100, 5, '{}', '{}', '[]', 5)"
        )
        await conn.execute(
            "INSERT INTO public.budget_cycles(cycle_start, cycle_end, confirmed)"
            " VALUES ($1, $2, true)",
            T0,
            T1,
        )
    finally:
        await conn.close()
