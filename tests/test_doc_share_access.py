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
from cowork.services.artifact_ownership import OwnerResolution
from cowork.turnqueue.share_tools import WebShareBackend
from _async_stub import awaitable
from tests._org_sharing import ADMIN, BOB, CAROL, EMAILS, artifact_rule

OWNER = TenantScope(org_mode=True, org_id="0a0a0a0a-0000-4000-8000-000000000001", user_id=ADMIN)
PROJECT_ID = "0d0d0d0d-0000-4000-8000-000000000001"
PASSWORD = "open sesame"
URL = "https://view.example/a/1"


@pytest.fixture
def doc(tmp_path, monkeypatch):
    """A doc its owner may share, with the rule MindsHub holds for it in ``rule``."""
    folder = create_doc(tmp_path, title="Launch plan", markdown="Launch is Nov 18.").folder
    artifact_id, metadata = ensure_full_id(folder)
    state = SimpleNamespace(folder=folder, id=artifact_id, rule=None)
    resolved = (SimpleNamespace(project_id=PROJECT_ID), folder, metadata, {})
    monkeypatch.setattr(aw, "_owner_workspace", awaitable(lambda *_args: resolved))
    monkeypatch.setattr(aw, "review_artifact_for_request", awaitable(lambda *_args: resolved))
    monkeypatch.setattr(
        "cowork.services.artifact_ownership.resolve_artifact_owner",
        lambda *_args: OwnerResolution(OWNER.user_id, "recorded"),
    )
    monkeypatch.setattr(publish, "_authorization_key", lambda *_args: "artifact/k")
    monkeypatch.setattr(publish, "_read_rule", lambda _key, _scope: state.rule)
    return state


def _published(doc, **entry) -> None:
    (doc.folder / ".published.json").write_text(json.dumps({DOC_HTML: {
        "report_id": "r1", "url": URL, "published": True, "artifact_key": "artifact/k", **entry,
    }}))


def _published_with_password(doc) -> None:
    _published(doc, mode="password", access_password=PASSWORD)


async def _share_tool(doc, **call) -> str:
    """The tool's answer for a call whose confirmation card is accepted."""
    backend = WebShareBackend(scope=OWNER, project_id=PROJECT_ID, principal=None, bearer_token="tok")
    backend.members = awaitable(lambda _emails: {EMAILS[CAROL]: CAROL})
    return await run_share_tool({"artifact": doc.id, **call}, backend, awaitable(lambda _prompt: "confirmed"))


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


async def test_the_share_tool_leaves_a_password_doc_to_the_share_dialog(doc):
    _published_with_password(doc)

    assert "opens for anyone with its password" in await _share_tool(doc, action="show")
    assert "is protected by a password" in await _share_tool(doc, people=[EMAILS[CAROL]])


async def test_the_share_tool_leaves_a_public_doc_as_it_is(doc):
    _published(doc, mode="public")

    assert "is already open to anyone with its link" in await _share_tool(doc, people=[EMAILS[CAROL]])


@pytest.mark.parametrize("url", [URL, ""], ids=["live", "first_publish_still_building"])
async def test_the_share_tool_keeps_everyone_a_restricted_doc_is_shared_with(doc, monkeypatch, url):
    _published(doc, mode="restricted", url=url)
    doc.rule = artifact_rule(people=[BOB], emails=["pat@client.example"])
    saved = []

    async def save(_scope, _project, _artifact_id, access, **_kwargs):
        saved.append(access)
        return {"url": URL}

    monkeypatch.setattr(aw, "save_artifact_access", save)

    await _share_tool(doc, people=[EMAILS[CAROL]])

    (access,) = saved
    assert access.allowed_user_ids == [BOB, CAROL]
    assert access.allowed_emails == ["pat@client.example"]
