"""The ``editor`` role of a doc: what it allows, over HTTP and to the person's agent."""
from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from _artifact_sharing import artifacts_shared_with_the_org  # noqa: F401
from fastapi import HTTPException

from cowork.api.v1.endpoints import artifact_workspace, docs
from cowork.common.settings.app_settings import TurnQueueSettings, get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.db.units import unit_session
from cowork.docs import access, live
from cowork.docs.live import tokens
from cowork.docs.service import create_doc
from cowork.docs.store import load_doc
from cowork.docs.tools import run_doc_tool
from cowork.models.artifact_identity import ArtifactIdentity
from cowork.models.project_access import ProjectAccess
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services import artifact_ownership as ownership
from cowork.services.artifact_access import ArtifactAccessUnavailable, viewer_role
from cowork.services.artifact_identity import artifact_key
from cowork.services.product_permissions import ProductPermissionUnavailable
from cowork.services.sharing_contract import ShareRole
from test_artifact_authorization_identity import _org_publisher, issuer  # noqa: F401
from test_artifact_ownership import make_project, project_root
from test_docs_endpoints import _PNG
from test_docs_remote import _context, _emit, _member

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects", "granted_product_permissions")


@pytest.fixture
def shared(tmp_path, monkeypatch, artifacts_shared_with_the_org):  # noqa: F811
    """Alice's doc, shared with the whole organization, and what MindsHub says of everyone's role in it."""
    alice, bob = str(uuid4()), str(uuid4())
    project = make_project(tmp_path, str(uuid4()))
    source = project_root(project)
    made = create_doc(source.base, title="Plan", markdown="Lead.", by="user")
    with unit_session(scope=_member(project, alice)) as session:
        ownership.record_artifact_owner(session, source.project_id, made.slug, alice, action="create")
    role = SimpleNamespace(now=None, asked=[])

    def answer(*, key, scope):
        role.asked.append((key, scope.user_id))
        if isinstance(role.now, Exception):
            raise role.now
        return role.now

    monkeypatch.setattr(access, "viewer_role", answer)
    monkeypatch.setattr(access, "get_changelog", lambda: True)
    monkeypatch.setattr(live, "available", lambda: True)
    monkeypatch.setattr(tokens, "_store", None)
    doc_id, key = load_doc(made.folder)["id"], artifact_key(str(uuid4()))
    with unit_session(scope=_member(project, alice)) as session:
        session.add(ArtifactIdentity(org_id=project.org_id, owner_keycloak_id=alice, local_artifact_id=UUID(doc_id).hex,
                                     canonical_artifact_id=key))
        session.commit()
    return SimpleNamespace(project=project, source=source, made=made, id=doc_id, key=key, role=role,
                           alice=_member(project, alice), bob=_member(project, bob))


def _ops(doc, text: str) -> docs._OpsBody:
    return docs._OpsBody(ops=[{"op": "update", "id": doc["tabs"][0]["blocks"][0]["id"], "set": {"text": text}}])


async def _edit(shared, scope, text: str = "Bob was here"):
    return await docs.edit_doc(str(shared.project.id), shared.id, _ops(shared.made.doc, text), scope=scope)


async def _join(shared, scope) -> dict:
    return json.loads((await docs.join_doc(str(shared.project.id), shared.id, scope=scope)).body)


async def test_an_editor_edits_and_the_history_stays_the_owners(shared):
    shared.role.now = ShareRole.EDITOR
    assert (await _edit(shared, shared.bob))["doc"]["tabs"][0]["blocks"][0]["text"] == "Bob was here"
    assert shared.role.asked == [(shared.key, shared.bob.user_id)]
    where = (str(shared.project.id), shared.id)
    for asked in (docs.doc_history(*where, scope=shared.bob), docs.doc_version(*where, 0, scope=shared.bob),
                  docs.restore_version(*where, 0, scope=shared.bob)):
        with pytest.raises(HTTPException) as err:
            await asked
        assert err.value.status_code == 403


@pytest.mark.parametrize("role", [ShareRole.COMMENTER, ShareRole.VIEWER, None])
async def test_no_lesser_role_edits(shared, role):
    shared.role.now = role
    with pytest.raises(HTTPException) as err:
        await _edit(shared, shared.bob)
    assert err.value.status_code == 403
    joined = await _join(shared, shared.bob)
    assert (joined["canEdit"], joined["canAskAgent"]) == (False, False)


async def test_nobody_asks_about_the_owner(shared):
    shared.role.now = ArtifactAccessUnavailable("down")
    await _edit(shared, shared.alice, "Mine")
    assert (await _join(shared, shared.alice))["canEdit"] is True and shared.role.asked == []


async def test_an_outage_is_no_refusal(shared):
    shared.role.now = ArtifactAccessUnavailable("down")
    for asked in (_edit(shared, shared.bob), _join(shared, shared.bob)):
        with pytest.raises(ProductPermissionUnavailable) as err:
            await asked
        assert err.value.status_code == 503


async def test_opening_tells_an_editor_so_and_get_does_not_ask(shared):
    shared.role.now = ShareRole.EDITOR
    got = await docs.get_doc(str(shared.project.id), shared.id, scope=shared.bob, clientId=None)
    assert got["capabilities"]["canEdit"] is False and shared.role.asked == []
    joined = await _join(shared, shared.bob)
    assert joined["canEdit"] is True and joined["canAskAgent"] is True
    assert (await tokens.get_token_store().take(joined["token"])).can_edit is True


async def test_an_image_is_an_editors_to_add(shared):
    async def body():
        yield _PNG

    request = SimpleNamespace(headers={}, stream=body)
    with pytest.raises(HTTPException) as err:
        await docs.add_doc_image(str(shared.project.id), shared.id, request, scope=shared.bob)
    assert err.value.status_code == 403
    shared.role.now = ShareRole.EDITOR
    kept = await docs.add_doc_image(str(shared.project.id), shared.id, request, scope=shared.bob)
    assert (shared.made.folder / kept["src"]).read_bytes() == _PNG


async def test_nobody_edits_without_the_permission_to_change_artifacts(shared, monkeypatch):
    lacking = SimpleNamespace(permission="artifact.manage")

    async def granted(_scope, permission):
        return permission != lacking.permission

    monkeypatch.setattr(docs.product_permissions, "has_product_permission", granted)
    shared.role.now = ShareRole.EDITOR
    for scope in (shared.alice, shared.bob):
        joined = await _join(shared, scope)
        assert (joined["canEdit"], joined["canAskAgent"]) == (False, False)
        for asked in (_edit(shared, scope), docs.add_doc_image(str(shared.project.id), shared.id, None, scope=scope)):
            with pytest.raises(HTTPException) as err:
                await asked
            assert err.value.status_code == 403
    lacking.permission = "product.execute"
    joined = await _join(shared, shared.bob)
    assert (joined["canEdit"], joined["canAskAgent"]) == (True, False)


async def test_the_role_edits_only_where_the_doc_is_among_the_persons_artifacts(shared, monkeypatch):
    real = docs.review_artifact_for_request

    async def seen(*args):
        source, folder, metadata, _is_own = await real(*args)
        return source, folder, metadata, False

    monkeypatch.setattr(docs, "review_artifact_for_request", seen)
    shared.role.now = ShareRole.EDITOR
    assert (await _join(shared, shared.bob))["canEdit"] is False
    with pytest.raises(HTTPException) as err:
        await _edit(shared, shared.bob)
    assert err.value.status_code == 403


async def test_a_doc_mindshub_gave_no_id_has_no_editors(shared):
    shared.role.now = ShareRole.EDITOR
    for pending in (True, False):
        with unit_session(scope=shared.alice) as session:
            row = session.exec(session.select(ArtifactIdentity)).one()
            if pending:
                row.canonical_artifact_id = None
                session.add(row)
            else:
                session.delete(row)
            session.commit()
        assert (await _join(shared, shared.bob))["canEdit"] is False
    assert shared.role.asked == []


async def test_a_role_the_owner_gives_reaches_the_editor(issuer, tmp_path, monkeypatch):  # noqa: F811
    """Through the real publish: the rule sits under the id MindsHub gave the doc, not the doc's own."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_DOC_COEDIT", "true")
    get_app_settings.cache_clear()
    monkeypatch.setattr(live, "available", lambda: True)
    monkeypatch.setattr(tokens, "_store", None)
    alice, bob, carol, dave = (str(uuid4()) for _ in range(4))
    project = make_project(tmp_path, str(uuid4()))
    source = project_root(project)
    made = create_doc(source.base, title="Plan", markdown="Lead.", by="user")
    with unit_session(scope=_member(project, alice)) as session:
        ownership.record_artifact_owner(session, source.project_id, made.slug, alice, action="create")
    publish, _uploads = _org_publisher(issuer, made.folder, _member(project, alice), project, monkeypatch)
    publish(ArtifactAccessRequest(mode="restricted", allowed_user_ids=[bob, carol], allowed_emails=[], org_allowed=False,
                                  roles={f"user:{bob}": "editor", f"user:{carol}": "commenter"}), owner_save=True)
    doc = SimpleNamespace(project=project, made=made, id=load_doc(made.folder)["id"])
    assert artifact_key(doc.id) not in issuer.rules
    assert (await _join(doc, _member(project, bob)))["canEdit"] is True
    assert (await _join(doc, _member(project, carol)))["canEdit"] is False
    with pytest.raises(HTTPException) as err:  # in the project, but the doc isn't shared with them
        await _join(doc, _member(project, dave))
    assert err.value.status_code == 404
    edit = {"doc": "Plan", "ops": [{"op": "edit_text", "find": "Lead", "replace": "Led"}]}
    assert (await run_doc_tool(_context(project, _member(project, bob)), "edit_doc", edit, _emit)).ok
    get_app_settings.cache_clear()


async def test_a_project_one_only_views_runs_no_agent(shared):
    shared.role.now = ShareRole.EDITOR
    with unit_session(scope=shared.alice) as session:
        session.add(ProjectAccess(project_id=shared.project.id, org_id=shared.project.org_id, owner_user_id=shared.alice.user_id,
                                  org_allowed=True, org_role="viewer"))
        session.commit()
    joined = await _join(shared, shared.bob)
    assert (joined["canEdit"], joined["canAskAgent"]) == (True, False)


async def test_changes_say_nothing_of_an_editors_right(shared, monkeypatch):
    async def told(*_args):
        return {"coedit": True, "batches": []}

    monkeypatch.setattr(docs, "_changes", told)
    answer = [await docs.doc_changes(str(shared.project.id), shared.id, clientId="c", rev=1, hash="h", scope=scope)
              for scope in (shared.alice, shared.bob)]
    assert [a.get("canEdit") for a in answer] == [True, None] and shared.role.asked == []


async def test_an_editors_agent_edits_and_an_outage_is_busy(shared):
    edit = {"doc": "Plan", "ops": [{"op": "edit_text", "find": "Lead", "replace": "Led"}]}
    agent = _context(shared.project, shared.bob)
    shared.role.now = ArtifactAccessUnavailable("down")
    refused = await run_doc_tool(agent, "edit_doc", edit, _emit)
    assert refused.text.startswith("Refused (busy)")
    shared.role.now = ShareRole.COMMENTER
    assert (await run_doc_tool(agent, "edit_doc", edit, _emit)).text.startswith("Refused (not_owner)")
    shared.role.now = ShareRole.EDITOR
    assert (await run_doc_tool(agent, "edit_doc", edit, _emit)).ok
    assert set(shared.role.asked) == {(shared.key, shared.bob.user_id)}


async def test_editing_together_off_takes_the_role_with_it(shared, monkeypatch):
    monkeypatch.setattr(access, "get_changelog", lambda: None)
    shared.role.now = ShareRole.EDITOR
    with pytest.raises(HTTPException) as err:
        await _edit(shared, shared.bob)
    assert err.value.status_code == 403
    edit = {"doc": "Plan", "ops": [{"op": "edit_text", "find": "Lead", "replace": "Led"}]}
    assert (await run_doc_tool(_context(shared.project, shared.bob), "edit_doc", edit, _emit)).text.startswith("Refused (not_owner)")
    await _edit(shared, shared.alice, "Mine")
    assert shared.role.asked == []


async def test_the_role_is_offered_on_a_doc_in_a_shared_project(shared, monkeypatch):
    async def offered(scope=shared.alice, folder=shared.made.folder) -> bool:
        return await artifact_workspace._offers_editor(scope, shared.source, folder)

    assert await offered()
    assert not await offered(scope=LOCAL_SCOPE)
    other = shared.source.base / "page"
    other.mkdir()
    assert not await offered(folder=other)
    with monkeypatch.context() as m:
        m.setattr(live, "available", lambda: False)
        assert not await offered()
    with unit_session(scope=shared.alice) as session:
        session.add(ProjectAccess(project_id=shared.project.id, org_id=shared.project.org_id, owner_user_id=shared.alice.user_id))
        session.commit()
    assert not await offered()


async def test_only_a_docs_members_can_be_made_editors(shared):
    async def refused(folder, roles) -> bool:
        try:
            await artifact_workspace._refuse_misplaced_editors(shared.alice, folder, roles)
        except HTTPException as err:
            assert err.status_code == 400
            return True
        return False

    other = shared.source.base / "page"
    other.mkdir()
    assert not await refused(shared.made.folder, {"org": "editor", "email:a@x.com": "viewer"})
    assert await refused(shared.made.folder, {" Email:a@x.com": "editor"})
    assert await refused(other, {"org": "editor"})
    assert not await refused(other, {"org": "commenter"}) and not await refused(other, None)


SETTINGS = TurnQueueSettings(auth_internal_base_url="http://auth", auth_internal_secret="s")
BOB = TenantScope(org_mode=True, org_id=str(uuid4()), user_id=str(uuid4()))


def _role(status: int, body, *, scope=BOB):
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(status, json=body)

    key = artifact_key(str(uuid4()))
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        role = viewer_role(key=key, scope=scope, settings=SETTINGS, client=client)
    assert sent == [("/v1/internal/artifact-access/check/", {
        "artifact_id": key, "viewer_sub": scope.user_id, "include_role": True, "activity_check": True})]
    return role


@pytest.mark.parametrize(("status", "body", "role"), [
    (200, {"allowed": True, "role": "editor"}, ShareRole.EDITOR),
    (200, {"allowed": True, "role": "commenter"}, ShareRole.COMMENTER),
    (200, {"allowed": True, "role": "owner"}, ShareRole.VIEWER),
    (200, {"allowed": True, "role": "new"}, ShareRole.VIEWER),
    (200, {"allowed": False, "role": None}, None),
    (403, {"allowed": False, "code": "organization_inactive"}, None),
])
def test_mindshubs_answer_is_the_role(status, body, role):
    assert _role(status, body) is role


@pytest.mark.parametrize(("status", "body"), [(503, {"allowed": False}), (500, {}), (404, {}), (200, []), (200, {"allowed": "yes"})])
def test_no_answer_is_an_outage(status, body):
    with pytest.raises(ArtifactAccessUnavailable):
        _role(status, body)
