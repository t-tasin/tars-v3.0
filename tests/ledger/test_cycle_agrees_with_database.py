import pytest

from tars.ledger.cycle import propose_next_cycle
from tests.db.helpers import call_fn, dt, execute, seed_budget_config, seed_cycle


@pytest.mark.parametrize(
    ("prev_start", "prev_end", "day"),
    [
        ("2031-03-02T00:00Z", "2031-04-05T00:00Z", 5),
        ("2031-03-02T00:00Z", "2031-04-05T00:00Z", 2),
        ("2031-03-02T00:00Z", "2031-04-05T00:00Z", 20),
        ("2031-01-01T00:00Z", "2031-01-31T00:00Z", 31),
        ("2031-01-01T00:00Z", "2031-02-28T00:00Z", 31),
        ("2031-01-01T00:00Z", "2031-02-28T00:00Z", 30),
        ("2032-01-01T00:00Z", "2032-01-31T00:00Z", 30),
        ("2031-11-01T00:00Z", "2031-12-20T00:00Z", 5),
        ("2031-11-01T00:00Z", "2031-12-31T00:00Z", 1),
        ("2031-01-01T00:00Z", "2031-01-30T00:00Z", 31),  # a one-day proposal
        ("2032-02-01T00:00Z", "2032-02-29T00:00Z", 29),  # a 29 February boundary
        ("2032-02-01T00:00Z", "2032-02-29T00:00Z", 31),
        ("2032-02-29T00:00Z", "2032-03-31T00:00Z", 29),  # a cycle that started on 29 February
    ],
)
async def test_python_proposal_matches_the_database_function(prev_start, prev_end, day, db_as):
    migrator = db_as("tars_migrator")
    await seed_budget_config(migrator)
    await execute(migrator, "UPDATE budget_config SET cycle_start_day=:d", d=day)
    await seed_cycle(migrator, dt(prev_start), dt(prev_end))
    await call_fn(migrator, "tars_ensure_cycle_at", dt(prev_end))
    rows = await execute(
        migrator,
        "SELECT cycle_start, cycle_end, confirmed FROM budget_cycles WHERE NOT confirmed",
    )
    proposal = propose_next_cycle(dt(prev_end), day)
    assert rows == [(proposal.start, proposal.end, proposal.confirmed)]
