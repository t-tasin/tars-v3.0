"""The first metric views, one definition each, readable by the read API only.

A metric is defined once, here, as a view named `metric_<name>`; every client reads the same
definition through the read API. Views run with the privileges of the role that queries them
(`security_invoker`), so a role only ever sees what its own table grants allow, and only the
read role is granted the views themselves.

Days are UTC days. Money stays NUMERIC; ratios are NULL, not zero, where their denominator is.

`metric_ledger_provider_delta` has two sets of figures. `delta` and `delta_ratio` are net: the
organisation's totals per day and model, where a gap in one workspace can cancel an opposite
gap in another. `gross_delta` (the sum of the absolute gaps of each workspace row) and
`gross_delta_ratio` show gaps that cancel. A ratio is NULL when the provider total is zero but
the gap is not: that is a breach, not a missing value.

Revision ID: 0005
Revises: 0004
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

READER = "tars_readapi"

# view name -> select statement
VIEWS: dict[str, str] = {
    "metric_cost_by_line_cycle": """
        SELECT c.cycle_start, c.cycle_end, c.confirmed, l.line,
               l.cap_usd AS cap, l.reserved_usd AS reserved, l.spent_usd AS spent
          FROM budget_cycles c
          JOIN budget_lines l ON l.cycle_start = c.cycle_start""",
    "metric_cost_by_purpose_day": """
        SELECT (created_at AT TIME ZONE 'UTC')::date AS day, purpose, provider, model,
               count(*) AS calls, sum(usd) AS usd,
               sum(tokens_in) AS tokens_in, sum(tokens_out) AS tokens_out
          FROM llm_calls
         GROUP BY 1, purpose, provider, model""",
    "metric_cache_hit_share": """
        SELECT (created_at AT TIME ZONE 'UTC')::date AS day, model,
               sum(cache_read)::numeric
                 / NULLIF(sum(cache_read) + sum(tokens_in) + sum(cache_write)
                          + sum(cache_write_1h), 0) AS cache_hit_share
          FROM llm_calls
         GROUP BY 1, model""",
    "metric_ledger_provider_delta": """
        SELECT day, model,
               sum(ledger_usd) AS ledger_usd, sum(provider_usd) AS provider_usd,
               sum(delta) AS delta,
               CASE WHEN sum(provider_usd) = 0
                    THEN CASE WHEN sum(ledger_usd) = 0 THEN 0 END
                    ELSE abs(sum(delta)) / sum(provider_usd) END AS delta_ratio,
               sum(abs(delta)) AS gross_delta,
               CASE WHEN sum(provider_usd) = 0
                    THEN CASE WHEN sum(abs(delta)) = 0 THEN 0 END
                    ELSE sum(abs(delta)) / sum(provider_usd) END AS gross_delta_ratio,
               bool_and(settled) AS settled, max(revisions) AS revisions
          FROM usage_reconciliations
         GROUP BY day, model""",
    "metric_grounding_rejection": """
        SELECT (created_at AT TIME ZONE 'UTC')::date AS day, check_type,
               count(*) AS checks, count(*) FILTER (WHERE NOT passed) AS rejected,
               (count(*) FILTER (WHERE NOT passed))::numeric / count(*) AS rejection_share
          FROM grounding_checks
         GROUP BY 1, check_type""",
    "metric_local_speed": """
        SELECT (created_at AT TIME ZONE 'UTC')::date AS day, model, count(*) AS calls,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY tokens_per_second)
                 AS median_tokens_per_second,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS median_latency_ms
          FROM llm_calls
         WHERE tokens_per_second IS NOT NULL
         GROUP BY 1, model""",
}


def upgrade() -> None:
    for name, select in VIEWS.items():
        op.execute(f"CREATE VIEW {name} WITH (security_invoker = true) AS {select}")
        op.execute(f"GRANT SELECT ON {name} TO {READER}")


def downgrade() -> None:
    for name in reversed(VIEWS):
        op.execute(f"DROP VIEW {name}")
