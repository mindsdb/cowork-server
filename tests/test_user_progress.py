"""ENG-5349: what a person has done so far, for anton's proactive mode.

Counted from our own records, per person: another member's work never makes
someone look experienced, and a failed read leaves the fields out rather than
failing the turn.
"""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from sqlmodel import Session

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import TenantScope
from cowork.db.session import get_engine
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.models.schedule import Schedule
from cowork.models.task_object import TaskObject
from cowork.services import user_progress as up

pytestmark = pytest.mark.asyncio

ALICE, BOB = str(uuid4()), str(uuid4())


def _seed(org: str, tmp_path):
    """Alice: two conversations, three artifacts (two in the first), one
    schedule. Bob, same org: one conversation, one artifact, one schedule."""
    with Session(get_engine(get_app_settings().database.uri)) as raw:
        project = Project(id=uuid4(), name="p", path=str(tmp_path / "p"), org_id=org)
        raw.add(project)
        raw.flush()
        a1 = Conversation(topic="a1", project_id=project.id, org_id=org, created_by=ALICE)
        a2 = Conversation(topic="a2", project_id=project.id, org_id=org, created_by=ALICE)
        b1 = Conversation(topic="b1", project_id=project.id, org_id=org, created_by=BOB)
        raw.add_all([a1, a2, b1])
        raw.flush()
        for conv, slug in ((a1, "x"), (a1, "y"), (a2, "z"), (b1, "w")):
            raw.add(TaskObject(conversation_id=conv.id, project_id=project.id, kind="artifact", ref=slug))
        raw.add(TaskObject(conversation_id=a1.id, project_id=project.id, kind="file", ref=str(uuid4())))
        for who in (ALICE, BOB):
            raw.add(Schedule(title="t", prompt="p", cadence="daily", project_id=project.id, model="m",
                             next_run_at=datetime.now(timezone.utc), org_id=org, created_by=who))
        raw.commit()
        return a1.id, a2.id, b1.id


async def test_counts_only_the_persons_own_work(tmp_path):
    org = str(uuid4())
    a1, _, _ = _seed(org, tmp_path)

    got = await up.user_progress(TenantScope(org_mode=True, org_id=org, user_id=ALICE), a1,
                                 connectors_total=2, plan="free")

    assert got == {"artifacts_total": 3, "artifacts_in_conversation": 2, "schedules_total": 1,
                   "first_conversation": False, "connectors_total": 2, "plan": "free"}


async def test_a_new_person_in_their_first_conversation(tmp_path):
    org = str(uuid4())
    _, _, b1 = _seed(org, tmp_path)
    newcomer = str(uuid4())
    with Session(get_engine(get_app_settings().database.uri)) as raw:
        conv = Conversation(topic="hi", project_id=raw.get(Conversation, b1).project_id, org_id=org, created_by=newcomer)
        raw.add(conv)
        raw.commit()
        cid = conv.id

    got = await up.user_progress(TenantScope(org_mode=True, org_id=org, user_id=newcomer), str(cid))

    assert got == {"artifacts_total": 0, "artifacts_in_conversation": 0, "schedules_total": 0,
                   "first_conversation": True}


async def test_a_failed_read_leaves_the_counts_out(monkeypatch):
    async def broken(fn, *, scope):
        raise RuntimeError("db down")

    monkeypatch.setattr(up, "run_db", broken)
    got = await up.user_progress(TenantScope(), uuid4(), connectors_total=1, plan="plus")
    assert got == {"connectors_total": 1, "plan": "plus"}


@pytest.mark.parametrize("bad", [True, -1, "3", None])
async def test_a_bad_connection_count_is_left_out(monkeypatch, bad):
    async def empty(fn, *, scope):
        return {}

    monkeypatch.setattr(up, "run_db", empty)
    assert await up.user_progress(TenantScope(), uuid4(), connectors_total=bad) == {}


async def test_the_desktop_plan_never_holds_the_turn(monkeypatch):
    import asyncio

    from cowork.common.settings import runtime_credential
    from cowork.services import mindshub_usage

    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: "tok")
    monkeypatch.setattr("cowork.build_info.desktop_account", lambda: {"user_id": ALICE})

    async def slow(**_):
        await asyncio.sleep(10)

    monkeypatch.setattr(mindshub_usage, "fetch_mindshub_usage", slow)
    monkeypatch.setattr(up, "PLAN_TIMEOUT_SECONDS", 0.05)
    assert await up.desktop_plan() is None


async def test_the_desktop_plan_reads_the_tier(monkeypatch):
    from types import SimpleNamespace

    from cowork.common.settings import runtime_credential
    from cowork.services import mindshub_usage

    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: "tok")
    monkeypatch.setattr("cowork.build_info.desktop_account", lambda: {"user_id": ALICE, "organization_id": "o"})

    async def view(**_):
        return SimpleNamespace(plan=SimpleNamespace(tier="plus"))

    monkeypatch.setattr(mindshub_usage, "fetch_mindshub_usage", view)
    assert await up.desktop_plan() == "plus"


async def test_no_credential_means_no_plan(monkeypatch):
    from cowork.common.settings import runtime_credential

    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: None)
    assert await up.desktop_plan() is None
