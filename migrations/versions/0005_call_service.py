"""Record which service made a model call.

The gateway authenticates each caller as a named service and now stores that name on the
call's row. The column is nullable (an in-process caller has no service). The name is a
lower-case identifier of at most 32 characters, so nothing else can be stored in it. The
gateway role already holds table-level INSERT and SELECT on `llm_calls`, and so do the
roles that read it, which covers the new column.

Revision ID: 0005
Revises: 0004
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE llm_calls ADD COLUMN service TEXT")
    op.execute(
        "ALTER TABLE llm_calls ADD CONSTRAINT llm_calls_service_name"
        " CHECK (service IS NULL OR service ~ '^[a-z0-9-]{1,32}$')"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE llm_calls DROP CONSTRAINT llm_calls_service_name")
    op.execute("ALTER TABLE llm_calls DROP COLUMN service")
