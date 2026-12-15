"""Who may change or remove a channel binding, through the real routes.

In org mode every member can see a binding that is unpinned or pinned to an
ownerless conversation (the runtime pins one on the first message), but only
the member who created it or an org admin may PATCH or DELETE it. A binding
with no recorded creator is admin-only. A binding pinned to an owned
conversation keeps that conversation's visibility rule, and local mode is
unaffected.
"""
from __future__ import annotations

import os
from uuid import UUID, uuid4

import pytest
from sqlmodel import select

from cowork.channels.plugins.discord import DiscordBridge
from cowork.channels.runtime import AntonChannelRuntime, LiveAdapterRegistry
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, scope_for_org
from cowork.db.session import get_open_session
from cowork.models.channel import ChannelBinding, ChannelSession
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

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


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
        for sess in session.exec(select(ChannelSession).where(ChannelSession.binding_id == binding_id)).all():
            session.delete(sess)
        session.flush()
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


# --- pinned by the runtime's first message to an ownerless conversation -----

def _project(tmp_path, created_by: str | None = None) -> UUID:
    """Org-wide with no creator; private to `created_by` otherwise."""
    session = get_open_session()
    try:
        project = Project(name=f"p-{uuid4().hex[:8]}", path=str(tmp_path), org_id=ORG, created_by=created_by)
        session.add(project)
        session.commit()
        return project.id
    finally:
        session.close()


def _serve_first_message(project_id: UUID, group_id: str, binding_id: UUID | None = None) -> UUID:
    """The runtime's first-message bookkeeping under its org scope (no user):
    creates the binding when none is given, and pins an ownerless conversation."""
    runtime = AntonChannelRuntime(LiveAdapterRegistry(), default_project_id=project_id)
    message = DiscordBridge({})._normalize_message(
        {"id": f"m-{group_id}", "channel_id": group_id, "content": "hello", "author": {"id": "42"}}
    )
    session = get_open_session()
    try:
        scoped = ScopedSession(session, scope_for_org(ORG))
        if binding_id is None:
            binding = runtime._resolve_or_create_binding(scoped, "discord", message)
        else:
            binding = scoped.get(ChannelBinding, binding_id)
        conversation = runtime._ensure_conversation(scoped, binding, shared=bool(message.message.is_group))
        runtime._touch_channel_session(scoped, binding, conversation, message)
        assert binding.anton_conversation_id == conversation.id and conversation.created_by is None
        return binding.id
    finally:
        session.close()


def _create_in_project(client, headers, project_id: UUID, group_id: str) -> UUID:
    res = client.post(
        BINDINGS, headers=headers,
        json={"channel_type": "discord", "external_group_id": group_id,
              "anton_project_id": str(project_id), "display_name": "before"},
    )
    assert res.status_code == 201, res.text
    return UUID(res.json()["id"])


def test_after_first_message_another_member_cannot_patch_or_delete(client, tmp_path):
    project_id = _project(tmp_path)
    group_id = f"g-{uuid4().hex[:8]}"
    binding_id = _create_in_project(client, AS_CREATOR, project_id, group_id)
    _serve_first_message(project_id, group_id, binding_id)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER, json={"display_name": "hijacked"})
        assert res.status_code == 403, res.text
        assert client.delete(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER).status_code == 403
        row = _row(binding_id)
        assert row is not None and row.display_name == "before" and row.anton_conversation_id is not None
    finally:
        _drop(binding_id)


def test_after_first_message_creator_can_patch_and_delete(client, tmp_path):
    project_id = _project(tmp_path)
    group_id = f"g-{uuid4().hex[:8]}"
    binding_id = _create_in_project(client, AS_CREATOR, project_id, group_id)
    _serve_first_message(project_id, group_id, binding_id)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_CREATOR, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert _row(binding_id).display_name == "after"
        assert client.delete(f"{BINDINGS}/{binding_id}", headers=AS_CREATOR).status_code == 204
        assert _row(binding_id) is None
    finally:
        _drop(binding_id)


def test_after_first_message_org_admin_can_patch_and_delete(client, tmp_path):
    project_id = _project(tmp_path)
    group_id = f"g-{uuid4().hex[:8]}"
    binding_id = _create_in_project(client, AS_CREATOR, project_id, group_id)
    _serve_first_message(project_id, group_id, binding_id)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert client.delete(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN).status_code == 204
        assert _row(binding_id) is None
    finally:
        _drop(binding_id)


def test_runtime_created_binding_is_admin_only_after_its_first_message(client, tmp_path):
    project_id = _project(tmp_path)
    binding_id = _serve_first_message(project_id, f"g-{uuid4().hex[:8]}")
    try:
        assert _row(binding_id).created_by is None
        for headers in (AS_CREATOR, AS_MEMBER):
            assert client.patch(
                f"{BINDINGS}/{binding_id}", headers=headers, json={"display_name": "after"}
            ).status_code == 403
            assert client.delete(f"{BINDINGS}/{binding_id}", headers=headers).status_code == 403
        assert _row(binding_id).display_name is None

        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert client.delete(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN).status_code == 204
        assert _row(binding_id) is None
    finally:
        _drop(binding_id)


# --- pinned to an owned conversation keeps the conversation-visibility rule -

def test_pinned_to_a_private_conversation_stays_hidden_from_other_members(client, tmp_path):
    conversation_id = _conversation(tmp_path, created_by=CREATOR)
    # No recorded creator: only the conversation's owner makes it CREATOR's to change.
    binding_id = _raw_binding(created_by=None, conversation_id=conversation_id)
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER, json={"display_name": "after"})
        assert res.status_code == 404
        assert client.delete(f"{BINDINGS}/{binding_id}", headers=AS_MEMBER).status_code == 404

        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_CREATOR, json={"display_name": "after"})
        assert res.status_code == 200, res.text
    finally:
        _drop(binding_id)


# --- can_edit in the routes list -------------------------------------------

def _listed_can_edit(client, headers, binding_id: UUID) -> bool:
    res = client.get(BINDINGS, headers=headers)
    assert res.status_code == 200, res.text
    [entry] = [b for b in res.json() if b["id"] == str(binding_id)]
    return entry["can_edit"]


def test_can_edit_follows_the_write_rule(client):
    binding_id = _create(client, AS_CREATOR)
    try:
        assert _listed_can_edit(client, AS_CREATOR, binding_id) is True
        assert _listed_can_edit(client, AS_MEMBER, binding_id) is False
        assert _listed_can_edit(client, AS_ADMIN, binding_id) is True
    finally:
        _drop(binding_id)


def test_can_edit_is_false_for_members_on_a_runtime_created_route(client, tmp_path):
    project_id = _project(tmp_path)
    binding_id = _serve_first_message(project_id, f"g-{uuid4().hex[:8]}")
    try:
        assert _listed_can_edit(client, AS_CREATOR, binding_id) is False
        assert _listed_can_edit(client, AS_MEMBER, binding_id) is False
        assert _listed_can_edit(client, AS_ADMIN, binding_id) is True
    finally:
        _drop(binding_id)


def test_can_edit_is_true_for_the_owner_of_the_pinned_conversation(client, tmp_path):
    conversation_id = _conversation(tmp_path, created_by=CREATOR)
    binding_id = _raw_binding(created_by=None, conversation_id=conversation_id)
    try:
        assert _listed_can_edit(client, AS_CREATOR, binding_id) is True
    finally:
        _drop(binding_id)


def test_create_and_patch_answers_carry_can_edit(client):
    res = client.post(
        BINDINGS, headers=AS_CREATOR,
        json={"channel_type": "discord", "external_group_id": f"g-{uuid4().hex[:8]}"},
    )
    assert res.status_code == 201, res.text
    binding_id = UUID(res.json()["id"])
    try:
        assert res.json()["can_edit"] is True
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        assert res.json()["can_edit"] is True
    finally:
        _drop(binding_id)


# --- an admin and a member's private project --------------------------------

def test_org_admin_can_relabel_a_route_into_a_members_private_project(client, tmp_path):
    project_id = _project(tmp_path, created_by=MEMBER)
    binding_id = _create_in_project(client, AS_MEMBER, project_id, f"g-{uuid4().hex[:8]}")
    try:
        res = client.patch(f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"display_name": "after"})
        assert res.status_code == 200, res.text
        row = _row(binding_id)
        assert row.display_name == "after" and row.anton_project_id == project_id
    finally:
        _drop(binding_id)


def test_moving_a_route_still_checks_the_new_project(client, tmp_path):
    binding_id = _create(client, AS_CREATOR)
    hidden_project_id = _project(tmp_path, created_by=MEMBER)
    try:
        res = client.patch(
            f"{BINDINGS}/{binding_id}", headers=AS_ADMIN, json={"anton_project_id": str(hidden_project_id)},
        )
        assert res.status_code == 400, res.text
        assert _row(binding_id).anton_project_id is None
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
