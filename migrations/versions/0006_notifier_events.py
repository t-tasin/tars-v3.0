"""The notifier appends events, and the event reader can find one type quickly.

The notifier announces a failed send as an event, so its role may insert into `events` and
use the sequence behind `events.seq`, exactly as the other event writers may, and nothing
more: it still cannot update or delete an event. Readers that follow one event type (the
notifier follows `alert.raised`) use an index on the type and the sequence number.

Revision ID: 0006
Revises: 0004
"""

from alembic import op

revision = "0006"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("GRANT INSERT ON events TO tars_notifier")
    op.execute("GRANT USAGE ON SEQUENCE events_seq_seq TO tars_notifier")
    op.execute("CREATE INDEX events_type_seq_idx ON events (type, seq)")


def downgrade() -> None:
    op.execute("DROP INDEX events_type_seq_idx")
    op.execute("REVOKE USAGE ON SEQUENCE events_seq_seq FROM tars_notifier")
    op.execute("REVOKE INSERT ON events FROM tars_notifier")
