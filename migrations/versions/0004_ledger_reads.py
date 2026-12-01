"""What the gateway needs to measure spend and enforce per-run and per-day caps.

The hard stop counts the provider's own dollar figure as well as the ledger's, so the
gateway may read two columns of `usage_reconciliations`: the day and the provider's
figure. Nothing else in that table, and no write of any kind. The per-day and per-run
cap checks look reservations up by agent and day and by run, so those get indexes. The daily spend sum filters settlements by a range of
timestamps, which a partial index on the settlement time serves.

Revision ID: 0004
Revises: 0003
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("GRANT SELECT (day, provider_usd) ON usage_reconciliations TO tars_gateway")
    op.execute(
        "CREATE INDEX budget_reservations_agent_created_idx"
        " ON budget_reservations (agent, created_at)"
    )
    op.execute("CREATE INDEX budget_reservations_run_idx ON budget_reservations (run_id)")
    op.execute(
        "CREATE INDEX budget_reservations_settled_at_idx"
        " ON budget_reservations (settled_at) WHERE state = 'settled'"
    )


def downgrade() -> None:
    op.execute("DROP INDEX budget_reservations_settled_at_idx")
    op.execute("DROP INDEX budget_reservations_run_idx")
    op.execute("DROP INDEX budget_reservations_agent_created_idx")
    op.execute("REVOKE SELECT (day, provider_usd) ON usage_reconciliations FROM tars_gateway")
