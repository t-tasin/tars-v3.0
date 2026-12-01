"""One database role per process, least-privilege grants and the cycle functions.

Roles are created NOLOGIN: logins and passwords are set on the host, never in a
migration. Roles are cluster-wide objects, so the downgrade leaves them in place and
removes only what lives in this database.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

ROLES = [
    "tars_migrator",
    "tars_gateway",
    "tars_creditmon",
    "tars_notifier",
    "tars_control",
    "tars_readapi",
    "tars_pipeline",
    "tars_evals",
    "tars_backup",
    "tars_phoenix",  # owns a separate database; no access to this one
]

BUDGET_READ = ["budget_config", "budget_cycles", "budget_lines", "budget_cap_raises"]
ALL_TABLES = [
    "events", "jobs", "approvals", "runs", "run_stages", "llm_calls", "budget_config",
    "budget_cycles", "budget_lines", "budget_reservations", "budget_cap_raises",
    "provider_blocks", "usage_reconciliations", "notifications", "prompt_versions",
    "run_tokens", "config_snapshots", "experiments", "eval_tasks", "eval_results",
    "grounding_checks", "control_actions", "control_state",
]  # fmt: skip

# role -> [(privileges, tables)]
GRANTS: dict[str, list[tuple[str, list[str]]]] = {
    "tars_gateway": [
        ("INSERT, SELECT", ["events", "llm_calls", "provider_blocks", "prompt_versions"]),
        ("INSERT, SELECT, UPDATE (revoked_at)", ["run_tokens"]),
        ("INSERT, UPDATE, SELECT", ["jobs"]),
        ("INSERT, SELECT, UPDATE (settled_usd, state, settled_at)", ["budget_reservations"]),
        ("SELECT", [*BUDGET_READ, "control_state"]),
        ("UPDATE (reserved_usd, spent_usd)", ["budget_lines", "budget_cycles"]),
    ],
    "tars_creditmon": [
        ("INSERT, SELECT", ["events", "notifications"]),
        ("SELECT, UPDATE (state, settled_at)", ["budget_reservations"]),
        ("INSERT, UPDATE, SELECT", ["usage_reconciliations"]),
        ("SELECT", [*BUDGET_READ, "llm_calls", "provider_blocks", "control_state"]),
    ],
    "tars_notifier": [
        ("SELECT", ["events"]),
        (
            "INSERT, SELECT, UPDATE (delivery_status, sent_at, attempts, last_error)",
            ["notifications"],
        ),
    ],
    "tars_control": [
        ("INSERT, SELECT", ["events", "control_actions", "budget_cap_raises"]),
        ("INSERT, UPDATE, SELECT", ["control_state", "approvals"]),
        ("SELECT, UPDATE (cleared_at, cleared_by_action)", ["provider_blocks"]),
        ("SELECT", [*BUDGET_READ, "budget_reservations", "jobs", "runs", "run_stages"]),
    ],
    "tars_readapi": [
        ("SELECT", [t for t in ALL_TABLES if t != "run_tokens"]),
    ],
    "tars_pipeline": [
        ("INSERT, SELECT", ["events", "grounding_checks", "approvals"]),
        ("INSERT, UPDATE, SELECT", ["runs", "run_stages"]),
        ("SELECT", ["control_state"]),
    ],
    "tars_evals": [
        ("INSERT, SELECT", ["events", "config_snapshots", "eval_tasks", "eval_results"]),
        ("INSERT, UPDATE, SELECT", ["runs", "run_stages", "experiments"]),
        ("SELECT", ["control_state"]),
    ],
    "tars_backup": [("SELECT", ALL_TABLES)],
}

# Roles that append to events need the sequence behind events.seq.
EVENT_WRITERS = [
    "tars_gateway", "tars_creditmon", "tars_control", "tars_pipeline", "tars_evals",
]  # fmt: skip

ENSURE_CYCLE_AT = """
CREATE FUNCTION public.tars_ensure_cycle_at(p_now timestamptz) RETURNS timestamptz
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $$
DECLARE
    c public.budget_cycles%ROWTYPE;
    cfg public.budget_config%ROWTYPE;
    first_of_month date;
    month_start date;
    last_day int;
    candidate timestamptz;
BEGIN
    SELECT * INTO c FROM public.budget_cycles
        WHERE confirmed AND cycle_start <= p_now ORDER BY cycle_start DESC LIMIT 1;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'no_cycle_seeded' USING ERRCODE = 'P0001';
    END IF;

    IF p_now >= c.cycle_end
       AND NOT EXISTS (SELECT 1 FROM public.budget_cycles WHERE NOT confirmed) THEN
        SELECT * INTO cfg FROM public.budget_config ORDER BY applied_at DESC, version DESC LIMIT 1;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'no_budget_config' USING ERRCODE = 'P0001';
        END IF;

        -- earliest midnight UTC on the configured day (clamped to the month's last day)
        -- strictly after the new cycle's start
        first_of_month := date_trunc('month', c.cycle_end AT TIME ZONE 'UTC')::date;
        FOR i IN 0..2 LOOP
            month_start := (first_of_month + make_interval(months => i))::date;
            last_day := extract(day FROM (month_start + interval '1 month - 1 day'))::int;
            candidate := (month_start + (least(cfg.cycle_start_day, last_day) - 1))::timestamp
                AT TIME ZONE 'UTC';
            EXIT WHEN candidate > c.cycle_end;
        END LOOP;

        INSERT INTO public.budget_cycles (
            cycle_start, cycle_end, confirmed, proposed_at, config_version, credit_usd,
            hard_stop_usd)
        VALUES (c.cycle_end, candidate, false, p_now, cfg.version, cfg.credit_usd,
                cfg.credit_usd - cfg.hard_stop_margin_usd)
        ON CONFLICT DO NOTHING;
    END IF;
    RETURN c.cycle_start;
END
$$"""

ENSURE_CYCLE = """
CREATE FUNCTION public.tars_ensure_cycle() RETURNS timestamptz
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $$
    SELECT public.tars_ensure_cycle_at(now())
$$"""

CONFIRM_CYCLE = """
CREATE FUNCTION public.tars_confirm_cycle(p_start timestamptz, p_end timestamptz, p_action uuid)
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

# function signature -> roles allowed to execute it
FUNCTIONS = {
    "tars_ensure_cycle_at(timestamptz)": ["tars_migrator"],
    "tars_ensure_cycle()": ["tars_migrator", "tars_gateway", "tars_creditmon"],
    "tars_confirm_cycle(timestamptz, timestamptz, uuid)": ["tars_migrator", "tars_control"],
}


# Roles allowed to connect to this database. TEMPORARY goes to nobody but the owner, so no
# service role can create a temporary table that shadows a real one.
CONNECT_ROLES = [r for r in ROLES if r != "tars_phoenix"]


def _on_current_database(sql: str) -> str:
    """A DO block that runs `sql` with {db} bound to the quoted current database name."""
    return f"DO $$ BEGIN EXECUTE format('{sql}', current_database()); END $$"


def upgrade() -> None:
    for role in ROLES:
        op.execute(
            f"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') "
            f"THEN CREATE ROLE {role} NOLOGIN; END IF; END $$"
        )

    # PostgreSQL 15+ already withholds CREATE on public from PUBLIC; say so explicitly.
    op.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
    op.execute(_on_current_database("REVOKE ALL ON DATABASE %I FROM PUBLIC"))
    op.execute(_on_current_database(f"GRANT CONNECT ON DATABASE %I TO {', '.join(CONNECT_ROLES)}"))

    for role, grants in GRANTS.items():
        for privileges, tables in grants:
            op.execute(f"GRANT {privileges} ON {', '.join(tables)} TO {role}")
    op.execute(f"GRANT USAGE ON SEQUENCE events_seq_seq TO {', '.join(EVENT_WRITERS)}")
    op.execute("GRANT SELECT ON SEQUENCE events_seq_seq TO tars_backup")

    # approvals: only the control role may decide; the pipeline may only ask.
    op.execute("ALTER TABLE approvals ENABLE ROW LEVEL SECURITY")
    op.execute(
        "CREATE POLICY pending_only ON approvals FOR INSERT TO tars_pipeline "
        "WITH CHECK (status = 'pending' AND decided_at IS NULL AND decided_by IS NULL)"
    )
    op.execute(
        "CREATE POLICY readers_select ON approvals FOR SELECT "
        "TO tars_pipeline, tars_readapi, tars_backup USING (true)"
    )
    op.execute("CREATE POLICY control_all ON approvals FOR ALL TO tars_control USING (true)")

    for body in (ENSURE_CYCLE_AT, ENSURE_CYCLE, CONFIRM_CYCLE):
        op.execute(body)
    for signature, roles in FUNCTIONS.items():
        op.execute(f"REVOKE EXECUTE ON FUNCTION {signature} FROM PUBLIC")
        op.execute(f"GRANT EXECUTE ON FUNCTION {signature} TO {', '.join(roles)}")


def downgrade() -> None:
    # CREATE on schema public stays revoked from PUBLIC: that is the PostgreSQL 17 default
    # state before this migration, so there is nothing to restore.
    for signature in FUNCTIONS:
        op.execute(f"DROP FUNCTION IF EXISTS {signature}")
    for policy in ("pending_only", "readers_select", "control_all"):
        op.execute(f"DROP POLICY IF EXISTS {policy} ON approvals")
    op.execute("ALTER TABLE approvals DISABLE ROW LEVEL SECURITY")
    roles = ", ".join(r for r in ROLES if r != "tars_migrator")
    op.execute(_on_current_database(f"REVOKE ALL ON DATABASE %I FROM {roles}"))
    op.execute(_on_current_database("GRANT CONNECT, TEMPORARY ON DATABASE %I TO PUBLIC"))
    op.execute(f"REVOKE ALL ON {', '.join(ALL_TABLES)} FROM {roles}")
    op.execute(f"REVOKE ALL ON SEQUENCE events_seq_seq FROM {roles}")
