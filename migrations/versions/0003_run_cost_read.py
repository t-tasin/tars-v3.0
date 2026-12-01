"""Let the run-recording roles total a run's LLM spend.

Finishing a run sets its total from `llm_calls`. The roles that write runs (pipeline and
evals) had no access to that table; this grants them read access to the two columns the
total needs, and nothing else.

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


def downgrade() -> None:
    op.execute(f"REVOKE SELECT (run_id, usd) ON llm_calls FROM {RUN_WRITERS}")
