from decimal import Decimal
from uuid import uuid4

import pytest

from tests.db.helpers import (
    ALL_ROLES,
    EXPECTED_TABLES,
    NON_CONTROL_ROLES,
    T0,
    T1,
    CheckViolation,
    InsufficientPrivilege,
    call_fn,
    dt,
    execute,
    seed_cycle,
)

CONTROL_WRITES = [
    "UPDATE approvals SET status='granted'",
    "INSERT INTO control_state(key,value) VALUES ('kill_switch','{\"engaged\":false}')",
    "UPDATE control_state SET value='{}'",
    "INSERT INTO budget_cap_raises(id,cycle_start,amount_usd)"
    " VALUES (gen_random_uuid(),'2031-04-05T00:00:00Z',1)",
    "UPDATE budget_cycles SET confirmed=true",
    "UPDATE budget_cycles SET cycle_end=now()",
    "INSERT INTO budget_cycles(cycle_start,cycle_end,confirmed)"
    " VALUES (now(), now()+interval '1 day', true)",
    "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
    " VALUES (gen_random_uuid(),'kill','kill_switch','cli','cli:test',now(),'done')",
    "UPDATE budget_config SET credit_usd=1000",
    "UPDATE budget_lines SET cap_usd=1000",
    "UPDATE provider_blocks SET cleared_at=now()",
]

INSERT_PENDING = (
    "INSERT INTO approvals(id,action,tier,subject,status,requested_by)"
    " VALUES (gen_random_uuid(),'deploy','L3','release','pending','agent:test')"
)
INSERT_GRANTED = (
    "INSERT INTO approvals(id,action,tier,subject,status,requested_by)"
    " VALUES (gen_random_uuid(),'deploy','L3','release','granted','agent:test')"
)
INSERT_DECIDED_PENDING = (
    "INSERT INTO approvals(id,action,tier,subject,status,requested_by,decided_by)"
    " VALUES (gen_random_uuid(),'deploy','L3','release','pending','agent:test','owner')"
)


@pytest.mark.parametrize("role", NON_CONTROL_ROLES)
@pytest.mark.parametrize("stmt", CONTROL_WRITES)
async def test_only_control_role_writes_control_tables(role, stmt, db_as):  # CTRL-02, SEC-04
    with pytest.raises(InsufficientPrivilege):
        await execute(db_as(role), stmt)


async def test_control_role_can_decide_approvals_and_set_state(db_as):
    await execute(db_as("tars_pipeline"), INSERT_PENDING)
    control = db_as("tars_control")
    await execute(
        control,
        "UPDATE approvals SET status='granted', decided_at=now(), decided_by='owner:test'",
    )
    assert await execute(control, "SELECT status, decided_by FROM approvals") == [
        ("granted", "owner:test")
    ]
    await execute(control, "UPDATE control_state SET value='{\"engaged\": true}'")
    rows = await execute(control, "SELECT value FROM control_state WHERE key='kill_switch'")
    assert rows == [({"engaged": True},)]
    await execute(
        control,
        "INSERT INTO control_actions(id,kind,subject,client,owner_identity,at,outcome)"
        " VALUES (gen_random_uuid(),'kill','kill_switch','cli','cli:test',now(),'done')",
    )
    assert await execute(control, "SELECT count(*) FROM control_actions") == [(1,)]


async def test_pipeline_may_insert_only_pending_approvals(db_as):  # CTRL-02
    await execute(db_as("tars_pipeline"), INSERT_PENDING)
    for statement in (INSERT_GRANTED, INSERT_DECIDED_PENDING):
        with pytest.raises((InsufficientPrivilege, CheckViolation)):
            await execute(db_as("tars_pipeline"), statement)
    assert await execute(db_as("tars_control"), "SELECT count(*) FROM approvals") == [(1,)]


async def test_pipeline_cannot_decide_approvals(db_as):  # CTRL-02
    await execute(db_as("tars_pipeline"), INSERT_PENDING)
    with pytest.raises(InsufficientPrivilege):
        await execute(db_as("tars_pipeline"), "UPDATE approvals SET status='granted'")
    with pytest.raises(InsufficientPrivilege):
        await execute(db_as("tars_pipeline"), "DELETE FROM approvals")


async def test_readapi_role_cannot_write_anything(db_as):  # OBS-06
    for t in EXPECTED_TABLES:
        with pytest.raises(InsufficientPrivilege):
            await execute(db_as("tars_readapi"), f"DELETE FROM {t}")
        with pytest.raises(InsufficientPrivilege):
            await execute(db_as("tars_readapi"), f"TRUNCATE {t}")


async def test_readapi_cannot_read_run_token_hashes(db_as):  # SEC-04
    with pytest.raises(InsufficientPrivilege):
        await execute(db_as("tars_readapi"), "SELECT * FROM run_tokens")
    assert await execute(db_as("tars_readapi"), "SELECT count(*) FROM events") == [(0,)]


async def test_gateway_updates_only_reserved_and_spent_on_budget_lines(db_as):
    migrator, gateway = db_as("tars_migrator"), db_as("tars_gateway")
    await seed_cycle(migrator, T0, T1)
    await execute(
        migrator,
        "INSERT INTO budget_lines(cycle_start, line, cap_usd) VALUES (:s, 'agents', 40)",
        s=T0,
    )
    await execute(gateway, "UPDATE budget_lines SET reserved_usd=1.5, spent_usd=2.25")
    await execute(gateway, "UPDATE budget_cycles SET reserved_usd=1.5, spent_usd=2.25")
    assert await execute(gateway, "SELECT reserved_usd, spent_usd FROM budget_lines") == [
        (Decimal("1.5"), Decimal("2.25"))
    ]
    for statement in (
        "UPDATE budget_lines SET cap_usd=1000",
        "UPDATE budget_lines SET line='x'",
        "DELETE FROM budget_lines",
        "INSERT INTO budget_lines(cycle_start, line, cap_usd) VALUES (now(), 'x', 1)",
        "UPDATE budget_cycles SET credit_usd=1000",
        "UPDATE budget_cycles SET hard_stop_usd=1000",
        "DELETE FROM budget_cycles",
    ):
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, statement)


async def _seed_reservation(migrator):
    await seed_cycle(migrator, T0, T1)
    await execute(
        migrator,
        "INSERT INTO budget_reservations(line, reserved_usd, cycle_start) VALUES ('agents', 2, :s)",
        s=T0,
    )


async def test_gateway_can_only_settle_reservations(db_as):
    migrator, gateway = db_as("tars_migrator"), db_as("tars_gateway")
    await _seed_reservation(migrator)
    await execute(
        gateway,
        "UPDATE budget_reservations SET settled_usd=1.5, state='settled', settled_at=now()",
    )
    assert await execute(gateway, "SELECT settled_usd, state FROM budget_reservations") == [
        (Decimal("1.5"), "settled")
    ]
    for statement in (
        "UPDATE budget_reservations SET reserved_usd=0",
        "UPDATE budget_reservations SET cycle_start=now()",
        "UPDATE budget_reservations SET line='other'",
        "DELETE FROM budget_reservations",
    ):
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, statement)


async def test_pipeline_cannot_write_jobs(db_as):
    for statement in (
        "INSERT INTO jobs(purpose) VALUES ('x')",
        "UPDATE jobs SET status='done'",
        "DELETE FROM jobs",
    ):
        with pytest.raises(InsufficientPrivilege):
            await execute(db_as("tars_pipeline"), statement)


async def test_gateway_sets_provider_blocks_but_cannot_clear_them(db_as):  # CTRL-02
    migrator, gateway, control = (
        db_as("tars_migrator"),
        db_as("tars_gateway"),
        db_as("tars_control"),
    )
    await seed_cycle(migrator, T0, T1)
    await execute(
        gateway,
        "INSERT INTO provider_blocks(id, cycle_start, kind, http_status, provider_message)"
        " VALUES (gen_random_uuid(), :s, 'org_spend_limit', 400, 'limit reached')",
        s=T0,
    )
    for statement in (
        "UPDATE provider_blocks SET cleared_at=now()",
        "UPDATE provider_blocks SET cleared_by_action=gen_random_uuid()",
        "DELETE FROM provider_blocks",
    ):
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, statement)
    await execute(control, "UPDATE provider_blocks SET cleared_at=now()")


async def test_cycle_functions_executable_only_by_their_roles(db_as):  # CTRL-02, SEC-04
    for role in NON_CONTROL_ROLES:
        with pytest.raises(InsufficientPrivilege):
            await call_fn(db_as(role), "tars_confirm_cycle", T0, T1, uuid4())
    for role in set(ALL_ROLES) - {"tars_gateway", "tars_creditmon", "tars_migrator"}:
        with pytest.raises(InsufficientPrivilege):
            await call_fn(db_as(role), "tars_ensure_cycle")
    for role in ALL_ROLES:
        if role != "tars_migrator":
            with pytest.raises(InsufficientPrivilege):
                await call_fn(db_as(role), "tars_ensure_cycle_at", T0)


async def test_cycle_boundaries_must_be_midnight_utc(db_as):
    migrator = db_as("tars_migrator")
    with pytest.raises(CheckViolation):
        await seed_cycle(migrator, dt("2031-03-02T15:00Z"), dt("2031-04-05T00:00Z"))
    with pytest.raises(CheckViolation):
        await seed_cycle(migrator, dt("2031-03-02T00:00Z"), dt("2031-04-05T00:00:01Z"))
    with pytest.raises(CheckViolation):
        await seed_cycle(migrator, dt("2031-04-05T00:00Z"), dt("2031-03-02T00:00Z"))


async def test_prompt_versions_are_insert_only(db_as):  # CORE-12
    gateway = db_as("tars_gateway")
    await execute(
        gateway,
        "INSERT INTO prompt_versions(hash, purpose, text) VALUES ('h1', 'triage', 'hello')",
    )
    for statement in ("UPDATE prompt_versions SET text='x'", "DELETE FROM prompt_versions"):
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, statement)


async def test_notifier_updates_only_delivery_columns(db_as):
    migrator, notifier = db_as("tars_migrator"), db_as("tars_notifier")
    await execute(
        migrator,
        "INSERT INTO notifications(id, kind) VALUES (gen_random_uuid(), 'alert')",
    )
    await execute(
        notifier, "UPDATE notifications SET delivery_status='sent', sent_at=now(), attempts=1"
    )
    for statement in ("UPDATE notifications SET kind='x'", "DELETE FROM notifications"):
        with pytest.raises(InsufficientPrivilege):
            await execute(notifier, statement)


async def test_notifier_may_append_events_but_not_change_or_remove_them(db_as):
    notifier = db_as("tars_notifier")
    await execute(
        notifier, "INSERT INTO events(type,source,trace_id) VALUES ('a','b',repeat('0',32))"
    )
    assert (await execute(notifier, "SELECT count(*) FROM events")) == [(1,)]
    for statement in ("UPDATE events SET type='x'", "DELETE FROM events", "TRUNCATE events"):
        with pytest.raises(InsufficientPrivilege):
            await execute(notifier, statement)


async def test_phoenix_role_has_no_access_to_core_tables(db_as):  # SEC-04
    for t in EXPECTED_TABLES:
        with pytest.raises(InsufficientPrivilege):
            await execute(db_as("tars_phoenix"), f"SELECT 1 FROM {t}")


async def test_gateway_reads_only_day_and_provider_figure_of_reconciliations(db_as):  # COST-08
    migrator, gateway = db_as("tars_migrator"), db_as("tars_gateway")
    await execute(
        migrator,
        "INSERT INTO usage_reconciliations(day, model, workspace_id, ledger_usd, provider_usd,"
        " delta) VALUES ('2031-03-10', 'm', 'w', 1, 2, 1)",
    )
    assert await execute(
        gateway, "SELECT day, sum(provider_usd) FROM usage_reconciliations GROUP BY day"
    ) == [(dt("2031-03-10T00:00Z").date(), Decimal(2))]
    for column in (
        "model", "workspace_id", "ledger_usd", "delta", "delta_ratio", "settled",
        "data_refreshed_at", "revisions", "first_read_at", "last_read_at", "alerted",
    ):  # fmt: skip
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, f"SELECT {column} FROM usage_reconciliations")
    with pytest.raises(InsufficientPrivilege):
        await execute(gateway, "SELECT * FROM usage_reconciliations")


async def test_gateway_cannot_write_reconciliations(db_as):
    migrator, gateway = db_as("tars_migrator"), db_as("tars_gateway")
    await execute(
        migrator,
        "INSERT INTO usage_reconciliations(day, model, workspace_id, ledger_usd, provider_usd,"
        " delta) VALUES ('2031-03-10', 'm', 'w', 1, 2, 1)",
    )
    for statement in (
        "INSERT INTO usage_reconciliations(day, model, workspace_id, ledger_usd, provider_usd,"
        " delta) VALUES ('2031-03-11', 'm', 'w', 1, 2, 1)",
        "UPDATE usage_reconciliations SET provider_usd=0",
        "DELETE FROM usage_reconciliations",
    ):
        with pytest.raises(InsufficientPrivilege):
            await execute(gateway, statement)


async def test_other_roles_gain_no_reconciliation_access_from_the_gateway_grant(db_as):
    for role in ("tars_pipeline", "tars_evals", "tars_notifier", "tars_control"):
        with pytest.raises(InsufficientPrivilege):
            await execute(db_as(role), "SELECT day FROM usage_reconciliations")
