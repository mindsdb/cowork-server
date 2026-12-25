"""How a doc is shared, as the owner's access route, the audience route and the
agent's share tool read it. A doc is published as its rendered page, so its
record sits under doc.html, not under the doc file its metadata names."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cowork.api.v1.endpoints import artifact_workspace as aw
from cowork.db.scoped import TenantScope
from cowork.docs.service import create_doc
from cowork.docs.store import DOC_HTML
from cowork.services import publish
from cowork.services.agent_share import run_share_tool
from cowork.services.artifact_identity import ensure_full_id
from cowork.turnqueue.share_tools import WebShareBackend
from _async_stub import awaitable
from tests._org_sharing import ADMIN, BOB, CAROL, artifact_rule

OWNER = TenantScope(org_mode=True, org_id="0a0a0a0a-0000-4000-8000-000000000001", user_id=ADMIN)
PROJECT_ID = "0d0d0d0d-0000-4000-8000-000000000001"
PASSWORD = "open sesame"
URL = "https://view.example/a/1"
CAROL_EMAIL = "carol@example.com"


@pytest.fixture
def doc(tmp_path, monkeypatch):
    """A doc its owner may share, with the rule MindsHub holds for it in ``rule``."""
    folder = create_doc(
        tmp_path / OWNER.org_id / "proj" / ".anton" / "artifacts", title="Launch plan", markdown="Launch is Nov 18."
    ).folder
    artifact_id, metadata = ensure_full_id(folder)
    source = SimpleNamespace(project_id=PROJECT_ID)
    state = SimpleNamespace(folder=folder, id=artifact_id, metadata=metadata, rule=None)
    resolved = (source, folder, metadata, {})
    monkeypatch.setattr(aw, "_owner_workspace", awaitable(lambda *_args: resolved))
    monkeypatch.setattr(aw, "review_artifact_for_request", awaitable(lambda *_args: resolved))
    monkeypatch.setattr(
        "cowork.services.artifact_ownership.resolve_artifact_owner",
        lambda *_args: SimpleNamespace(owner_user_id=OWNER.user_id, unknown=False),
    )
    monkeypatch.setattr(publish, "_authorization_key", lambda *_args: "artifact/k")
    monkeypatch.setattr(publish, "stored_rule_under", lambda _keys, _scope: state.rule)
    monkeypatch.setattr(publish, "held_rule_under", lambda _keys, _scope: state.rule)
    return state


def _published(doc, **entry) -> None:
    (doc.folder / ".published.json").write_text(json.dumps({DOC_HTML: {
        "report_id": "r1", "url": URL, "published": True, "artifact_key": "artifact/k", **entry,
    }}))


def _published_with_password(doc) -> None:
    _published(doc, mode="password", requires_password=True, access_password=PASSWORD)


async def _share_tool(doc, asked: list[str], **call) -> str:
    backend = WebShareBackend(scope=OWNER, project_id=PROJECT_ID, principal=None, bearer_token="tok")
    backend._ids["plan"] = doc.id

    async def ask(prompt: str) -> str:
        asked.append(prompt)
        return "confirmed"

    return await run_share_tool({"artifact": "plan", **call}, backend, ask)


async def test_the_owner_reads_a_password_docs_mode_and_password(doc):
    _published_with_password(doc)

    state = await aw.artifact_access(PROJECT_ID, doc.id, OWNER)

    assert (state.access_mode, state.access_protected, state.access_password) == ("password", True, PASSWORD)
    assert (state.report_id, state.artifact_key) == ("r1", "artifact/k")


async def test_the_audience_route_reads_a_password_doc_without_its_password(doc):
    _published_with_password(doc)

    state = await aw.artifact_audience(PROJECT_ID, doc.id, OWNER, None)

    assert state.access_mode == "password"
    assert PASSWORD not in state.model_dump_json()


async def test_the_owner_reads_a_website_doc_as_a_website(doc):
    _published(doc, mode="website")

    state = await aw.artifact_access(PROJECT_ID, doc.id, OWNER)

    assert (state.access_mode, state.report_id) == ("website", "r1")


async def test_the_owner_reads_a_restricted_doc_with_its_rule_and_its_pages_ids(doc):
    _published(doc, mode="restricted")
    doc.rule = artifact_rule(people=[BOB])

    state = await aw.artifact_access(PROJECT_ID, doc.id, OWNER)

    assert (state.access_mode, state.allowed_user_ids) == ("restricted", [BOB])
    assert (state.report_id, state.artifact_key) == ("r1", "artifact/k")


@pytest.mark.parametrize("entry", [None, {"mode": "password", "access_password": PASSWORD, "published": False}])
async def test_a_doc_with_no_live_page_reads_as_unpublished(doc, entry):
    if entry is not None:
        _published(doc, **entry)

    state = await aw.artifact_access(PROJECT_ID, doc.id, OWNER)

    assert (state.access_mode, state.access_password, state.report_id) == ("public", "", "")


async def test_the_share_tool_leaves_a_password_doc_to_the_share_dialog(doc, monkeypatch):
    _published_with_password(doc)
    monkeypatch.setattr(WebShareBackend, "members", awaitable(lambda _self, _emails: {CAROL_EMAIL: CAROL}))
    asked: list[str] = []

    shown = await _share_tool(doc, asked, action="show")
    answer = await _share_tool(doc, asked, people=[CAROL_EMAIL])

    assert "opens for anyone with its password" in shown
    assert "is protected by a password" in answer
    assert asked == []


async def test_the_share_tool_keeps_everyone_a_restricted_doc_is_shared_with(doc, monkeypatch):
    _published(doc, mode="restricted")
    doc.rule = artifact_rule(people=[BOB], emails=["pat@client.example"])
    monkeypatch.setattr(WebShareBackend, "members", awaitable(lambda _self, _emails: {CAROL_EMAIL: CAROL}))
    saved = []

    async def save(_scope, _project, _artifact_id, access, **_kwargs):
        saved.append(access)
        return {"url": URL}

    monkeypatch.setattr(aw, "save_artifact_access", save)

    await _share_tool(doc, [], people=[CAROL_EMAIL])

    (access,) = saved
    assert access.allowed_user_ids == [BOB, CAROL]
    assert access.allowed_emails == ["pat@client.example"]
