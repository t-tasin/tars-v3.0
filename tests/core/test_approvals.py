from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import DBAPIError

from tars.core.approvals import (
    ApprovalEngine,
    ApprovalNotFoundError,
    ApprovalNotPendingError,
)
from tars.core.bus import EventBus
from tars.core.events_query import events_after
from tests.db.helpers import InsufficientPrivilege, _unwrap

HOUR = timedelta(hours=1)


@pytest.fixture
def asker(db, bus) -> ApprovalEngine:
    """The engine as a pipeline process sees it: it may only ask."""
    return ApprovalEngine(db, bus)


@pytest.fixture
def decider(db_as, redis) -> ApprovalEngine:
    """The engine as the control service sees it: the only role that may decide."""
    control = db_as("tars_control")
    return ApprovalEngine(control, EventBus(redis, control))


async def _types(db) -> list[str]:
    return [e.type for _, e in await events_after(db, after_seq=None)]


async def test_request_creates_pending_row_and_fires_event(asker, db):  # CTRL-02
    run = uuid4()

    approval = await asker.request("send_email", "L3", "weekly digest", HOUR, "agent:test", run)

    assert approval.status == "pending"
    assert approval.tier == "L3"
    assert approval.subject == "weekly digest"
    assert approval.requested_by == "agent:test"
    assert approval.run_id == run
    assert approval.expires_at is not None
    assert await _types(db) == ["approval.requested"]
    fetched = await asker.get(approval.id)
    assert fetched == approval


async def test_request_event_carries_the_run_id(asker, db):
    run = uuid4()

    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test", run)

    [(_, event)] = await events_after(db, after_seq=None)
    assert event.run_id == run
    assert event.payload["approval_id"] == str(approval.id)


async def test_grant_transitions_status_and_fires_event(asker, decider, db):
    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test")

    granted = await decider.grant(approval.id, decided_by="owner")

    assert granted.status == "granted"
    assert granted.decided_by == "owner"
    assert granted.decided_at is not None
    assert "approval.granted" in await _types(db)


async def test_deny_transitions_status_and_fires_event(asker, decider, db):
    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test")

    denied = await decider.deny(approval.id, decided_by="owner")

    assert denied.status == "denied"
    assert denied.decided_by == "owner"
    assert "approval.denied" in await _types(db)


async def test_pipeline_role_cannot_grant_or_deny(asker):  # CTRL-02
    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test")

    for decide in (asker.grant, asker.deny):
        with pytest.raises(DBAPIError) as raised:
            await decide(approval.id, decided_by="agent:test")
        assert isinstance(_unwrap(raised.value), InsufficientPrivilege)
    assert (await asker.get(approval.id)).status == "pending"


async def test_grant_already_decided_raises_and_does_not_double_publish(asker, decider, db):
    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test")
    await decider.grant(approval.id, decided_by="owner")
    before = (await _types(db)).count("approval.granted")

    with pytest.raises(ApprovalNotPendingError):
        await decider.grant(approval.id, decided_by="owner")

    assert (await _types(db)).count("approval.granted") == before


async def test_deny_already_decided_raises(asker, decider):
    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test")
    await decider.deny(approval.id, decided_by="owner")

    with pytest.raises(ApprovalNotPendingError):
        await decider.deny(approval.id, decided_by="owner")


async def test_decision_cannot_be_reversed(asker, decider):
    approval = await asker.request("send_email", "L3", "x", HOUR, "agent:test")
    await decider.deny(approval.id, decided_by="owner")

    with pytest.raises(ApprovalNotPendingError):
        await decider.grant(approval.id, decided_by="owner")

    assert (await decider.get(approval.id)).status == "denied"


async def test_grant_nonexistent_raises_not_found(decider):
    with pytest.raises(ApprovalNotFoundError):
        await decider.grant(UUID(int=0), decided_by="owner")


async def test_grant_expired_but_unswept_raises_not_pending(asker, decider, db):
    """A lapsed TTL blocks granting even before expire_stale has run."""
    approval = await asker.request("send_email", "L3", "x", -HOUR, "agent:test")

    with pytest.raises(ApprovalNotPendingError):
        await decider.grant(approval.id, decided_by="owner")

    assert "approval.granted" not in await _types(db)
    assert (await decider.get(approval.id)).status == "pending"


async def test_expire_stale_sweeps_lapsed_pending_rows(asker, decider, db):
    lapsed = await asker.request("send_email", "L3", "x", -HOUR, "agent:test")
    live = await asker.request("publish", "L3", "y", HOUR, "agent:test")

    swept = await decider.expire_stale()

    assert [a.id for a in swept] == [lapsed.id]
    assert swept[0].status == "expired"
    assert (await decider.get(lapsed.id)).status == "expired"
    assert (await decider.get(live.id)).status == "pending"
    assert (await _types(db)).count("approval.expired") == 1
    assert await decider.expire_stale() == []


async def test_list_pending_excludes_expired_unswept_and_decided(asker, decider):
    pending = await asker.request("a", "L3", "x", HOUR, "agent:test")
    await asker.request("b", "L3", "x", -HOUR, "agent:test")
    decided = await asker.request("c", "L3", "x", HOUR, "agent:test")
    await decider.grant(decided.id, decided_by="owner")

    assert [a.id for a in await asker.list_pending()] == [pending.id]


async def test_get_returns_none_for_unknown_id(asker):
    assert await asker.get(UUID(int=0)) is None
