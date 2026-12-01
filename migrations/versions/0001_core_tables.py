"""Core tables, indexes and the seeded control state.

Revision ID: 0001
Revises:
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES = [
    "control_state",
    "control_actions",
    "grounding_checks",
    "eval_results",
    "eval_tasks",
    "experiments",
    "config_snapshots",
    "run_tokens",
    "prompt_versions",
    "notifications",
    "usage_reconciliations",
    "provider_blocks",
    "budget_cap_raises",
    "budget_reservations",
    "budget_lines",
    "budget_cycles",
    "budget_config",
    "llm_calls",
    "run_stages",
    "runs",
    "approvals",
    "jobs",
    "events",
]

# Dollar columns are NUMERIC(14,6); every timestamp is TIMESTAMPTZ.
UPGRADE_SQL = [
    """
    CREATE TABLE events (
        seq BIGSERIAL NOT NULL UNIQUE,
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        v SMALLINT NOT NULL DEFAULT 1,
        type TEXT NOT NULL,
        source TEXT NOT NULL,
        payload JSONB NOT NULL DEFAULT '{}',
        run_id UUID,
        trace_id CHAR(32) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    "CREATE INDEX events_run_id_idx ON events (run_id)",
    """
    CREATE TABLE jobs (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        purpose TEXT NOT NULL,
        spec JSONB NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'queued',
        result JSONB,
        reserved_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        actual_usd NUMERIC(14,6),
        host TEXT,
        run_id UUID,
        budget_line TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE control_actions (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        kind TEXT NOT NULL,
        subject TEXT NOT NULL,
        client TEXT NOT NULL,
        owner_identity TEXT NOT NULL,
        at TIMESTAMPTZ NOT NULL DEFAULT now(),
        outcome TEXT NOT NULL CHECK (outcome IN ('done', 'refused')),
        detail JSONB NOT NULL DEFAULT '{}'
    )""",
    """
    CREATE TABLE control_state (
        key TEXT PRIMARY KEY,
        value JSONB NOT NULL,
        changed_by_action UUID REFERENCES control_actions (id),
        changed_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE approvals (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        action TEXT NOT NULL,
        tier TEXT NOT NULL,
        subject TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'granted', 'denied', 'expired')),
        expires_at TIMESTAMPTZ,
        decided_at TIMESTAMPTZ,
        decided_by TEXT,
        run_id UUID,
        requested_by TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE runs (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        agent TEXT NOT NULL,
        kind TEXT NOT NULL,
        subject_ref TEXT,
        status TEXT NOT NULL DEFAULT 'running',
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        ended_at TIMESTAMPTZ,
        total_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        config_hash TEXT
    )""",
    """
    CREATE TABLE run_stages (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        run_id UUID NOT NULL REFERENCES runs (id),
        stage TEXT NOT NULL,
        status TEXT NOT NULL,
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        ended_at TIMESTAMPTZ,
        stop_reason TEXT,
        trace_id CHAR(32)
    )""",
    "CREATE INDEX run_stages_run_id_idx ON run_stages (run_id)",
    """
    CREATE TABLE llm_calls (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        run_id UUID,
        purpose TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        alias TEXT,
        tokens_in INTEGER NOT NULL DEFAULT 0,
        tokens_out INTEGER NOT NULL DEFAULT 0,
        cache_write INTEGER NOT NULL DEFAULT 0,
        cache_write_1h INTEGER NOT NULL DEFAULT 0,
        cache_read INTEGER NOT NULL DEFAULT 0,
        batch BOOLEAN NOT NULL DEFAULT false,
        usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        price_version TEXT NOT NULL,
        price_tier TEXT NOT NULL DEFAULT 'base' CHECK (price_tier IN ('base', 'upper')),
        latency_ms INTEGER,
        ttft_ms INTEGER,
        tokens_per_second DOUBLE PRECISION,
        prompt_hash TEXT,
        trace_id CHAR(32) NOT NULL,
        status TEXT NOT NULL,
        reservation_id UUID,
        escalated_from TEXT,
        budget_line TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    "CREATE INDEX llm_calls_run_id_idx ON llm_calls (run_id)",
    "CREATE INDEX llm_calls_created_at_idx ON llm_calls (created_at)",
    """
    CREATE TABLE budget_config (
        version TEXT PRIMARY KEY,
        credit_usd NUMERIC(14,6) NOT NULL,
        hard_stop_margin_usd NUMERIC(14,6) NOT NULL,
        lines JSONB NOT NULL,
        agent_caps JSONB NOT NULL,
        thresholds JSONB NOT NULL,
        cycle_start_day SMALLINT NOT NULL CHECK (cycle_start_day BETWEEN 1 AND 31),
        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE budget_cycles (
        cycle_start TIMESTAMPTZ PRIMARY KEY,
        cycle_end TIMESTAMPTZ NOT NULL,
        confirmed BOOLEAN NOT NULL DEFAULT false,
        confirmed_by_action UUID REFERENCES control_actions (id),
        proposed_at TIMESTAMPTZ,
        config_version TEXT REFERENCES budget_config (version),
        credit_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        hard_stop_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        reserved_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        spent_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        CONSTRAINT budget_cycles_end_after_start CHECK (cycle_end > cycle_start),
        CONSTRAINT budget_cycles_midnight_utc CHECK (
            (cycle_start AT TIME ZONE 'UTC')::time = TIME '00:00'
            AND (cycle_end AT TIME ZONE 'UTC')::time = TIME '00:00'
        )
    )""",
    """
    CREATE UNIQUE INDEX budget_cycles_one_unconfirmed
        ON budget_cycles ((true)) WHERE NOT confirmed""",
    """
    CREATE TABLE budget_lines (
        cycle_start TIMESTAMPTZ NOT NULL REFERENCES budget_cycles (cycle_start),
        line TEXT NOT NULL,
        cap_usd NUMERIC(14,6) NOT NULL,
        reserved_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        spent_usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        PRIMARY KEY (cycle_start, line)
    )""",
    """
    CREATE TABLE budget_reservations (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        line TEXT NOT NULL,
        run_id UUID,
        reserved_usd NUMERIC(14,6) NOT NULL,
        settled_usd NUMERIC(14,6),
        state TEXT NOT NULL DEFAULT 'open'
            CHECK (state IN ('open', 'settled', 'released', 'orphaned')),
        cycle_start TIMESTAMPTZ NOT NULL REFERENCES budget_cycles (cycle_start),
        agent TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        settled_at TIMESTAMPTZ
    )""",
    "CREATE INDEX budget_reservations_state_created_idx ON budget_reservations (state, created_at)",
    """
    CREATE TABLE budget_cap_raises (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        cycle_start TIMESTAMPTZ NOT NULL REFERENCES budget_cycles (cycle_start),
        line TEXT,
        amount_usd NUMERIC(14,6) NOT NULL,
        control_action_id UUID NOT NULL REFERENCES control_actions (id),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE provider_blocks (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        cycle_start TIMESTAMPTZ NOT NULL REFERENCES budget_cycles (cycle_start),
        kind TEXT NOT NULL
            CHECK (kind IN ('org_spend_limit', 'workspace_spend_limit', 'credit_exhausted')),
        http_status INTEGER NOT NULL,
        provider_message TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        cleared_at TIMESTAMPTZ,
        cleared_by_action UUID REFERENCES control_actions (id)
    )""",
    """
    CREATE TABLE usage_reconciliations (
        day DATE NOT NULL,
        model TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        ledger_usd NUMERIC(14,6) NOT NULL,
        provider_usd NUMERIC(14,6) NOT NULL,
        delta NUMERIC(14,6) NOT NULL,
        delta_ratio NUMERIC(14,6),
        settled BOOLEAN NOT NULL DEFAULT false,
        data_refreshed_at TIMESTAMPTZ,
        revisions INTEGER NOT NULL DEFAULT 0,
        first_read_at TIMESTAMPTZ,
        last_read_at TIMESTAMPTZ,
        alerted BOOLEAN NOT NULL DEFAULT false,
        PRIMARY KEY (day, model, workspace_id)
    )""",
    """
    CREATE TABLE notifications (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        kind TEXT NOT NULL,
        threshold NUMERIC(14,6),
        cycle_start TIMESTAMPTZ REFERENCES budget_cycles (cycle_start),
        sent_at TIMESTAMPTZ,
        delivery_status TEXT NOT NULL DEFAULT 'pending'
            CHECK (delivery_status IN ('pending', 'sent', 'failed')),
        payload JSONB NOT NULL DEFAULT '{}',
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        source_event_seq BIGINT UNIQUE
    )""",
    """
    CREATE UNIQUE INDEX notifications_credit_threshold_once
        ON notifications (kind, threshold, cycle_start) WHERE kind = 'credit_threshold'""",
    """
    CREATE TABLE prompt_versions (
        hash TEXT PRIMARY KEY,
        purpose TEXT NOT NULL,
        text TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE run_tokens (
        token_sha256 TEXT PRIMARY KEY,
        run_id UUID NOT NULL,
        purpose TEXT NOT NULL,
        budget_line TEXT NOT NULL,
        run_cap_usd NUMERIC(14,6) NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL,
        revoked_at TIMESTAMPTZ
    )""",
    "CREATE INDEX run_tokens_run_id_idx ON run_tokens (run_id)",
    """
    CREATE TABLE config_snapshots (
        hash TEXT PRIMARY KEY,
        prompt_hashes JSONB NOT NULL,
        models JSONB NOT NULL,
        harness_flags JSONB NOT NULL,
        code_commit TEXT NOT NULL,
        dataset_version TEXT NOT NULL
    )""",
    """
    CREATE TABLE experiments (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        hypothesis TEXT NOT NULL,
        variable TEXT NOT NULL,
        config_hash TEXT NOT NULL REFERENCES config_snapshots (hash),
        dataset_version TEXT NOT NULL,
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        ended_at TIMESTAMPTZ,
        usd NUMERIC(14,6),
        summary JSONB
    )""",
    """
    CREATE TABLE eval_tasks (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        suite TEXT NOT NULL,
        version TEXT NOT NULL,
        source_ref TEXT NOT NULL,
        inputs JSONB NOT NULL,
        oracle_ref TEXT NOT NULL
    )""",
    """
    CREATE TABLE eval_results (
        experiment_id UUID NOT NULL REFERENCES experiments (id),
        task_id UUID NOT NULL REFERENCES eval_tasks (id),
        attempt INTEGER NOT NULL,
        outcome JSONB NOT NULL,
        usd NUMERIC(14,6) NOT NULL DEFAULT 0,
        trace_id CHAR(32) NOT NULL,
        run_id UUID,
        PRIMARY KEY (experiment_id, task_id, attempt)
    )""",
    """
    CREATE TABLE grounding_checks (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        run_id UUID,
        output_ref TEXT NOT NULL,
        check_type TEXT NOT NULL,
        passed BOOLEAN NOT NULL,
        detail JSONB NOT NULL DEFAULT '{}',
        attempt INTEGER NOT NULL DEFAULT 1,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    "CREATE INDEX grounding_checks_run_id_idx ON grounding_checks (run_id)",
    """INSERT INTO control_state (key, value) VALUES ('kill_switch', '{"engaged": false}')""",
]


def upgrade() -> None:
    for statement in UPGRADE_SQL:
        op.execute(statement)


def downgrade() -> None:
    for table in TABLES:
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
