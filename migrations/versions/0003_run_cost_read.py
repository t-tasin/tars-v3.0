"""Run cost reads for the run recorders, and delivery tracking for jobs.

Finishing a run sets its total from `llm_calls`. The roles that write runs (pipeline and
evals) had no access to that table; this grants them read access to the two columns the
total needs, and nothing else.

Jobs also record when they were claimed and how many times, so a job stranded in
`dispatched` can be re-queued a bounded number of times.

Revision ID: 0003
Revises: 0002
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

RUN_WRITERS = "tars_pipeline, tars_evals"


def upgrade() -> None:
    op.execute(f"GRANT SELECT (run_id, usd) ON llm_calls TO {RUN_WRITERS}")
    op.execute("ALTER TABLE jobs ADD COLUMN claimed_at TIMESTAMPTZ")
    op.execute("ALTER TABLE jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")


def downgrade() -> None:
    op.execute("ALTER TABLE jobs DROP COLUMN attempts")
    op.execute("ALTER TABLE jobs DROP COLUMN claimed_at")
    op.execute(f"REVOKE SELECT (run_id, usd) ON llm_calls FROM {RUN_WRITERS}")
