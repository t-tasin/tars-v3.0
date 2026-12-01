from decimal import Decimal

from sqlalchemy import select

from tars.core.db import Database, async_dsn
from tars.core.models import BudgetConfigRow
from tars.core.settings import ServiceSettings


def test_dsn_is_normalised_to_the_asyncpg_driver():
    assert async_dsn("postgresql://u:p@h:5432/d") == "postgresql+asyncpg://u:p@h:5432/d"
    assert async_dsn("postgresql+asyncpg://u:p@h/d") == "postgresql+asyncpg://u:p@h/d"


def test_service_settings_reads_the_prefixed_dsn_as_a_secret(monkeypatch):
    monkeypatch.setenv("TARS_DATABASE_DSN", "postgresql://svc:pw@db/tars")
    settings = ServiceSettings()
    assert "pw" not in repr(settings)
    assert settings.database_dsn.get_secret_value() == "postgresql://svc:pw@db/tars"


async def test_session_round_trips_money_as_decimal(migrated_db):
    database = Database(migrated_db.role_dsn("tars_migrator"))
    try:
        async with database.session() as session:
            session.add(
                BudgetConfigRow(
                    version="v1",
                    credit_usd=Decimal("100.123456"),
                    hard_stop_margin_usd=Decimal("5"),
                    lines={},
                    agent_caps={},
                    thresholds=[],
                    cycle_start_day=5,
                )
            )
            await session.commit()
        async with database.session() as session:
            row = (await session.execute(select(BudgetConfigRow))).scalar_one()
        assert row.credit_usd == Decimal("100.123456")
        assert row.applied_at.utcoffset().total_seconds() == 0
    finally:
        await database.dispose()
