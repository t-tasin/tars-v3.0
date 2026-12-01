"""What the gateway needs to measure spend and enforce per-run and per-day caps.

The hard stop counts the provider's own dollar figure as well as the ledger's, so the
gateway may read two columns of `usage_reconciliations`: the day and the provider's
figure. Nothing else in that table, and no write of any kind. The per-day and per-run
cap checks look reservations up by agent and day and by run, so those get indexes. The
daily spend sum filters settlements by a range of timestamps, which a partial index on
the settlement time serves.

Confirming a cycle now takes the predecessor cycle's row lock before it confirms, so a
confirmation cannot commit between the checks of a reservation in flight.

Revision ID: 0004
Revises: 0003
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

CONFIRM_CYCLE_WITH_PREDECESSOR_LOCK = """
CREATE OR REPLACE FUNCTION public.tars_confirm_cycle(
    p_start timestamptz, p_end timestamptz, p_action uuid)
RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $$
DECLARE
    cfg public.budget_config%ROWTYPE;
BEGIN
    IF p_action IS NULL
       OR NOT EXISTS (SELECT 1 FROM public.control_actions WHERE id = p_action) THEN
        RAISE EXCEPTION 'cycle_confirm_refused: unknown control action' USING ERRCODE = 'P0001';
    END IF;
    -- Lock the predecessor first (ascending start order, as every reservation does) so a
    -- confirmation cannot commit between a reservation's checks: it waits for any reservation
    -- holding the predecessor, and a later reservation sees it.
    PERFORM 1 FROM public.budget_cycles WHERE confirmed AND cycle_start < p_start
        ORDER BY cycle_start DESC LIMIT 1 FOR UPDATE;
    PERFORM 1 FROM public.budget_cycles WHERE cycle_start = p_start AND NOT confirmed FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'cycle_confirm_refused: no unconfirmed cycle at that start'
            USING ERRCODE = 'P0001';
    END IF;
    IF p_end <= p_start THEN
        RAISE EXCEPTION 'cycle_confirm_refused: end not after start' USING ERRCODE = 'P0001';
    END IF;
    IF (p_end AT TIME ZONE 'UTC')::time <> TIME '00:00' THEN
        RAISE EXCEPTION 'cycle_confirm_refused: end not at midnight UTC' USING ERRCODE = 'P0001';
    END IF;
    SELECT * INTO cfg FROM public.budget_config ORDER BY applied_at DESC, version DESC LIMIT 1;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'cycle_confirm_refused: no budget config' USING ERRCODE = 'P0001';
    END IF;

    UPDATE public.budget_cycles
        SET cycle_end = p_end, confirmed = true, confirmed_by_action = p_action
        WHERE cycle_start = p_start;
    INSERT INTO public.budget_lines (cycle_start, line, cap_usd)
        SELECT p_start, key, value::numeric FROM jsonb_each_text(cfg.lines);
END
$$"""

CONFIRM_CYCLE_ORIGINAL = """
CREATE OR REPLACE FUNCTION public.tars_confirm_cycle(
    p_start timestamptz, p_end timestamptz, p_action uuid)
RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $$
DECLARE
    cfg public.budget_config%ROWTYPE;
BEGIN
    IF p_action IS NULL
       OR NOT EXISTS (SELECT 1 FROM public.control_actions WHERE id = p_action) THEN
        RAISE EXCEPTION 'cycle_confirm_refused: unknown control action' USING ERRCODE = 'P0001';
    END IF;
    PERFORM 1 FROM public.budget_cycles WHERE cycle_start = p_start AND NOT confirmed FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'cycle_confirm_refused: no unconfirmed cycle at that start'
            USING ERRCODE = 'P0001';
    END IF;
    IF p_end <= p_start THEN
        RAISE EXCEPTION 'cycle_confirm_refused: end not after start' USING ERRCODE = 'P0001';
    END IF;
    IF (p_end AT TIME ZONE 'UTC')::time <> TIME '00:00' THEN
        RAISE EXCEPTION 'cycle_confirm_refused: end not at midnight UTC' USING ERRCODE = 'P0001';
    END IF;
    SELECT * INTO cfg FROM public.budget_config ORDER BY applied_at DESC, version DESC LIMIT 1;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'cycle_confirm_refused: no budget config' USING ERRCODE = 'P0001';
    END IF;

    UPDATE public.budget_cycles
        SET cycle_end = p_end, confirmed = true, confirmed_by_action = p_action
        WHERE cycle_start = p_start;
    INSERT INTO public.budget_lines (cycle_start, line, cap_usd)
        SELECT p_start, key, value::numeric FROM jsonb_each_text(cfg.lines);
END
$$"""


def upgrade() -> None:
    op.execute(CONFIRM_CYCLE_WITH_PREDECESSOR_LOCK)  # CREATE OR REPLACE keeps owner and grants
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
    op.execute(CONFIRM_CYCLE_ORIGINAL)
