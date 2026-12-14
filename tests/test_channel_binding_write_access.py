"""Who may change or remove a channel binding, through the real routes.

In org mode every member can see an unpinned binding, but only the member who
created it or an org admin may PATCH or DELETE it. A binding with no recorded
creator is admin-only. Pinned bindings keep their conversation-visibility rule,
and local mode is unaffected.
"""
from __future__ import annotations

import os
from uuid import UUID, uuid4

import pytest
from sqlmodel import select

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import get_open_session
from cowork.models.channel import ChannelBinding
from cowork.models.conversation import Conversation
from cowork.models.project import Project

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
CREATOR = "11111111-1111-4111-8111-111111111111"
MEMBER = "22222222-2222-4222-8222-222222222222"
ADMIN = "33333333-3333-4333-8333-333333333333"

AS_CREATOR = {"X-User-Id": CREATOR, "X-Organization-Id": ORG}
AS_MEMBER = {"X-User-Id": MEMBER, "X-Organization-Id": ORG}
AS_ADMIN = {"X-User-Id": ADMIN, "X-Organization-Id": ORG, "X-User-Roles": "manage-organization"}

BINDINGS = "/api/v1/channels/bindings"


@pytest.fixture(scope="module")
def client():
    saved = {k: os.environ.get(k) for k in ("COWORK_TENANCY_MODE", "COWORK_IDENTITY_ENFORCE")}
    os.environ["COWORK_TENANCY_MODE"] = "org"
    os.environ["COWORK_IDENTITY_ENFORCE"] = "enforce"
    get_app_settings.cache_clear()
    try:
        from fastapi.testclient import TestClient
        from cowork.server import create_app

        # No `with`: skipping the lifespan skips boot migrations and background workers.
        test_client = TestClient(create_app())
        try:
            yield test_client
        finally:
            test_client.close()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_app_settings.cache_clear()


def _create(client, headers) -> UUID:
    res = client.post(
        BINDINGS, headers=headers,
        json={"channel_type": "discord", "external_group_id": f"g-{uuid4().hex[:8]}", "display_name": "before"},
    )
    assert res.status_code == 201, res.text
    return UUID(res.json()["id"])


def _row(binding_id: UUID) -> ChannelBinding | None:
    session = get_open_session()
    try:
        return session.get(ChannelBinding, binding_id)
    finally:
        session.close()


def _raw_binding(*, created_by: str | None, conversation_id: UUID | None = None) -> UUID:
    """Written raw so the row keeps exactly the creator and pin given."""
    session = get_open_session()
    try:
        binding = ChannelBinding(
            channel_type="discord", external_group_id=f"g-{uuid4().hex[:8]}", external_thread_key="__default__",
            display_name="before", org_id=ORG, created_by=created_by, anton_conversation_id=conversation_id,
        )
        session.add(binding)
        session.commit()
        return binding.id
    finally:
        session.close()


def _conversation(tmp_path, created_by: str | None) -> UUID:
    session = get_open_session()
    try:
        project = Project(name=f"p-{uuid4().hex[:8]}", path=str(tmp_path), org_id=ORG)
        session.add(project)
        session.commit()
        conv = Conversation(topic="chat", project_id=project.id, org_id=ORG, created_by=created_by)
        session.add(conv)
        session.commit()
        return conv.id
    finally:
        session.close()


def _drop(binding_id: UUID) -> None:
    session = get_open_session()
    try:
        row = session.get(ChannelBinding, binding_id)
        if row is not None:
            session.delete(row)
            session.commit()
    finally:
        session.close()


# --- unpinned, created through the route ------------------------------------

def test_create_records_the_caller_as_creator(client):
    binding_id = _create(client, AS_CREATOR)
    try:
        assert _row(binding_id).created_by == CREATOR
    finally:
        _drop(binding_id)


def test_creator_can_patch_and_delete(client):
    binding_id = _create(client, AS_CREATOR)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_CREATOR, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert _row(binding_id).display_name == "after"

        res = client.delete(f"{BINDINGS}/{binding_id}", headers=AS_CREATOR)
        assert res.status_code == 204, res.text
        assert _row(binding_id) is None
    finally:
        _drop(binding_id)


def test_another_member_sees_it_but_cannot_patch_it(client):
    binding_id = _create(client, AS_CREATOR)
    try:
        listed = client.get(BINDINGS, headers=AS_MEMBER)
        assert str(binding_id) in {b["id"] for b in listed.json()}

        res = client.patch(
            f"{BINDINGS}/{binding_id}", headers=AS_MEMBER,
            json={"display_name": "hijacked", "instructions": "do something else"},
        )
        assert res.status_code == 403, res.text
        row = _row(binding_id)
        assert row.display_name == "before"
        assert row.instructions is None
    finally:
        _drop(binding_id)


def test_another_member_cannot_delete_it(client):
    binding_id = _create(client, AS_CREATOR)
    try:
        res = client.delete(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER)
        assert res.status_code == 403, res.text
        assert _row(binding_id) is not None
    finally:
        _drop(binding_id)


def test_org_admin_can_patch_and_delete_a_members_binding(client):
    binding_id = _create(client, AS_CREATOR)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert _row(binding_id).display_name == "after"

        res = client.delete(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN)
        assert res.status_code == 204, res.text
        assert _row(binding_id) is None
    finally:
        _drop(binding_id)


# --- unpinned with no recorded creator (runtime-created or older rows) ------

def test_binding_with_no_creator_is_admin_only(client):
    binding_id = _raw_binding(created_by=None)
    try:
        for headers in (AS_CREATOR, AS_MEMBER):
            assert client.patch(
                f"{BINDINGS}/{binding_id}", headers=headers, json={"display_name": "after"}
            ).status_code == 403
            assert client.delete(f"{BINDINGS}/{binding_id}", headers=headers).status_code == 403
        assert _row(binding_id).display_name == "before"

        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        res = client.delete(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN)
        assert res.status_code == 204, res.text
        assert _row(binding_id) is None
    finally:
        _drop(binding_id)


# --- pinned bindings keep the conversation-visibility rule ------------------

def test_pinned_to_a_private_conversation_stays_hidden_from_other_members(client, tmp_path):
    conversation_id = _conversation(tmp_path, created_by=CREATOR)
    binding_id = _raw_binding(created_by=CREATOR, conversation_id=conversation_id)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER, json={"display_name": "after"})
        assert res.status_code == 404
        assert client.delete(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER).status_code == 404

        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_CREATOR, json={"display_name": "after"})
        assert res.status_code == 200, res.text
    finally:
        _drop(binding_id)


# --- local mode -------------------------------------------------------------

@pytest.fixture()
def local_client(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    from fastapi.testclient import TestClient
    from cowork.server import create_app

    test_client = TestClient(create_app())
    try:
        yield test_client
    finally:
        test_client.close()
        get_app_settings.cache_clear()


def test_local_mode_binding_is_editable_and_removable(local_client):
    res = local_client.post(BINDINGS, json={"channel_type": "discord", "external_group_id": f"g-{uuid4().hex[:8]}"})
    assert res.status_code == 201, res.text
    binding_id = res.json()["id"]
    try:
        res = local_client.patch(f"{BINDINGS}/{binding_id}", json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert local_client.delete(f"{BINDINGS}/{binding_id}").status_code == 204
    finally:
        _drop(UUID(binding_id))
