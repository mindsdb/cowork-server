"""A later window approval publishes a signed ticket and its Findings without reopening Plan."""

import asyncio
import json
from dataclasses import dataclass
from uuid import UUID, uuid4

import httpx
import pytest

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.factory import findings_sync, linear_provider
from cowork.factory.contract import LINEAR_TICKET_REFUSALS, WORK_ITEM_LINEAR_TICKET_PATH
from cowork.factory.models import AskRow, FactoryProjectLinearTeam, FactoryWorkItemRow
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_findings_sync import DocumentService, World
from tests.factory.test_handoffs import asks, running
from tests.factory.test_launch_go import BEARER, WINDOW
from tests.factory.test_linear_handoff import DRAFT, TICKET, _choose_no_ticket, external_card
from tests.factory.test_linear_writes import CREDENTIAL_SHAPED
from tests.factory.test_start_draft_sign_off import answer

caller = mcp.caller
api = start_box.api
START = start_box.START


class TicketService(DocumentService):
    workspace = "workspace"
    lose_issue_reply = False

    def respond(self, request):
        operation = json.loads(request.content)["query"].split()[1].split("(")[0]
        response = super().respond(request)
        if operation == "FactoryDocumentViewer":
            reply = response.json()
            reply["data"]["viewer"]["organization"]["id"] = self.workspace
            return httpx.Response(200, json=reply)
        if self.lose_issue_reply and operation == "FactoryLinearCreate":
            self.lose_issue_reply = False
            return httpx.Response(502, text="Response lost")
        return response


@dataclass
class Later:
    web: httpx.AsyncClient
    service: TicketService
    target: dict[str, str]
    fields: dict[str, str]
    draft_id: str

    @property
    def findings(self):
        return World(self.target["db_uri"], self.target["work_item_id"], self.service)

    @property
    def path(self):
        return WORK_ITEM_LINEAR_TICKET_PATH.format(work_item_id=self.target["work_item_id"])

    def read(self):
        return get_work_item(**self.target)

    async def preview(self):
        response = await self.web.get(self.path, headers=START)
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "no-store"
        return response.json()

    async def edits(self):
        return {"revision": (await self.preview())["revision"], "sync_findings": True,
                "title": "Keep the cursor", "description": DRAFT + "\n\nInclude a regression test."}

    async def approve(self, body):
        return await self.web.post(self.path, headers=START, json=body)


@pytest.fixture
async def later(request, caller, api, factory_home, factory_work_item_project, monkeypatch):
    project_id = UUID(factory_work_item_project)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Project, project_id).code_connections = [{"provider": "linear", "name": "tracker"}]
        db.add(FactoryProjectLinearTeam(project_id=project_id, connection_name="tracker", team_key="ENG"))
    service = TicketService()
    fields = {"access_token": "local-test"}

    def adapter(scope):
        integration = DeveloperIntegrationService(scope, transport=httpx.MockTransport(service.respond))
        monkeypatch.setattr(integration.connections, "runtime_fields", lambda *_: fields)
        return integration

    monkeypatch.setattr(linear_provider, "DeveloperIntegrationService", adapter)
    item, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT)
        draft, = asks(scope)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        if getattr(request, "param", None) == "lost_plan":
            service.lose_issue_reply = True
            args = {**TICKET, "title": "Plan's first proposal"}
            task = asyncio.create_task(mcp.library_call(client, token, "linear_issue_create", **args))
            card = await external_card(scope, task)
            posted = await web.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json={
                "decision": "allow_once", "title": args["title"], "description": args["description"],
            })
            assert posted.status_code == 200 and "linear_failed" in await asyncio.wait_for(task, timeout=10)
            # A new bridge has a fresh call id even though the helper always sends JSON-RPC id 1.
            client.headers["X-Cowork-MCP-Client"] = uuid4().hex
        await _choose_no_ticket(web=web, client=client, scope=scope, token=token)
        target = dict(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
        before = [row.ask_id for row in asks(scope)]
        yield Later(web, service, target, fields, draft.ask_id)
        assert [row.ask_id for row in asks(scope)] == before


def refused(response, code):
    assert response.status_code == LINEAR_TICKET_REFUSALS[code], response.text
    assert response.json()["detail"] == code


async def test_dismissing_the_preview_keeps_findings_local(later):
    later.findings.write("Local observations")
    await later.preview()
    later.findings.reconcile()
    assert findings_sync.status(**later.target).state == "local"
    assert not later.read().sources and not later.service.documents and not later.service.posts


async def test_review_is_private_and_double_approval_links_once_in_build(later):
    initial = later.read()
    later.findings.write("A note from before creation.")
    with write_transaction(db_uri=later.target["db_uri"]) as db:
        row = db.get(FactoryWorkItemRow, initial.id)
        row.flow_step, row.agent_step = "build", "code"
    shown = await later.preview()
    assert shown["connection"] == "tracker"
    assert shown["card"] == {"kind": "ticket", "team": "ENG", "team_name": "Engineering",
                             "title": initial.title, "description": DRAFT, "priority": initial.priority}
    body = await later.edits()
    assert later.service.posts == [] and not later.service.documents
    responses = await asyncio.gather(later.approve(body), later.approve(body))
    success, duplicate = sorted(responses, key=lambda r: r.status_code)
    assert success.status_code == 200, success.text
    refused(duplicate, "not_allowed")
    refused(await later.web.get(later.path, headers=START), "not_allowed")
    current = later.read()
    assert (current.no_ticket_by, current.no_ticket_at) == (later.target["owner_user_id"], initial.no_ticket_at)
    assert current.no_ticket_at and (current.flow_step, current.agent_step) == ("build", "code")
    source, = current.sources
    assert success.json() == {"source": source.model_dump(mode="json"), "findings_sync_started": True}
    (operation, args), = later.service.posts
    assert operation == "FactoryLinearCreate"
    fields = args["input"]
    assert fields["title"] == body["title"] and fields["description"] == body["description"]
    assert fields["teamId"] == "team-ENG" and fields["priority"] == initial.priority
    document, = later.service.documents.values()
    assert document["issue"]["id"] == fields["id"] and document["content"] == "A note from before creation."
    later.findings.write("A Library edit.")
    later.findings.reconcile()
    assert document["content"] == "A Library edit."
    document["content"] = "A Linear edit."
    later.findings.reconcile()
    assert later.findings.read().body_markdown == "A Linear edit."
    state = findings_sync.status(**later.target)
    assert state.state == "synced" and state.destination.issue_id == fields["id"]
    assert state.destination.ticket == source.ref and state.destination.page_id == initial.findings_page_id


async def test_requires_owner_window_explicit_consent_and_visible_edits(later):
    body = await later.edits()
    for headers, status in [(BEARER, 403), (WINDOW, 401)]:
        assert (await later.web.get(later.path, headers=headers)).status_code == status
        assert (await later.web.post(later.path, headers=headers, json=body)).status_code == status
    for field in ({"sync_findings": False}, {"sync_findings": 1}, {"team": "OTHER"}, {"connection": "other"},
                  {"owner_user_id": "anyone"}, {"title": "  "}):
        assert (await later.approve({**body, **field})).status_code == 422
    without = body.copy()
    del without["sync_findings"]
    assert (await later.approve(without)).status_code == 422
    refused(await later.approve({**body, "description": CREDENTIAL_SHAPED}), "linear_text_refused")
    path = WORK_ITEM_LINEAR_TICKET_PATH.format(work_item_id=uuid4())
    refused(await later.web.get(path, headers=START), "not_found")
    refused(await later.web.post(path, headers=START, json=body), "not_found")
    assert not later.service.posts and not later.service.documents


@pytest.mark.parametrize(("change", "code"), [
    ("viewer", "linear_changed"), ("draft", "linear_changed"), ("priority", "linear_changed"),
    ("team", "linear_changed"), ("connection", "linear_changed"), ("owner", "not_found"),
    ("missing", "linear_connection_missing"), ("ambiguous", "connection_ambiguous"),
    ("no_team", "linear_team_missing"), ("unusable", "linear_connection_unusable"),
    ("unsigned", "not_allowed"), ("unmarked", "not_allowed"),
])
async def test_recheck_the_approved_destination_and_signed_plan(later, change, code):
    body = await later.edits()
    item = later.read()
    with write_transaction(db_uri=later.target["db_uri"]) as db:
        project = db.get(Project, UUID(item.project_id))
        team = db.get(FactoryProjectLinearTeam, project.id)
        row = db.get(FactoryWorkItemRow, item.id)
        if change == "viewer":
            later.service.viewer = "another"
        elif change in ("draft", "unsigned"):
            db.get(AskRow, later.draft_id).summary = "A new Plan" if change == "draft" else ""
        elif change == "priority":
            row.priority = (item.priority + 1) % 5
        elif change == "team":
            later.service.malformed = ("FactoryLinearTeam", {"teams": {"nodes": [
                {"id": "new-team", "key": "ENG", "name": "Engineering"},
            ]}})
        elif change == "connection":
            project.code_connections = [{"provider": "linear", "name": "new"}]
            team.connection_name = "new"
        elif change == "owner":
            row.owner_user_id = "another"
        elif change == "missing":
            project.code_connections = []
        elif change == "ambiguous":
            project.code_connections = [*project.code_connections, {"provider": "linear", "name": "other"}]
        elif change == "no_team":
            db.delete(team)
        elif change == "unusable":
            later.fields.clear()
        else:
            row.no_ticket_at = row.no_ticket_by = None
    refused(await later.approve(body), code)
    assert not later.service.posts and not later.service.documents


@pytest.mark.parametrize("change", ["none", "team", "workspace"])
async def test_lost_issue_response_reuses_the_reserved_issue(later, change):
    later.service.lose_issue_reply = True
    body = await later.edits()
    refused(await later.approve(body), "linear_failed")
    assert not later.read().sources and not later.service.documents
    if change == "workspace":
        later.service.workspace = "another"
        refused(await later.web.get(later.path, headers=START), "linear_changed")
        refused(await later.approve(body), "linear_changed")
        assert not later.read().sources and not later.service.documents
        later.service.workspace = "workspace"
    if change == "team":
        issue = later.service.issues[later.service.posts[0][1]["input"]["id"]]
        original = issue["team"]
        issue["team"] = {"id": "team-OPS", "key": "OPS"}
        refused(await later.approve(body), "linear_changed")
        assert not later.read().sources and not later.service.documents
        issue["team"] = original
    assert (await later.approve(body)).status_code == 200
    assert len(later.service.posts) == 1 and later.service.creates == 1


@pytest.mark.parametrize("field", ["title", "description", "priority"])
async def test_recovery_never_overwrites_an_unseen_linear_edit(later, field):
    later.service.lose_issue_reply = True
    body = await later.edits()
    refused(await later.approve(body), "linear_failed")
    issue = later.service.issues[later.service.posts[0][1]["input"]["id"]]
    value = (issue["priority"] + 1) % 5 if field == "priority" else "A teammate's change"
    issue[field] = value
    refused(await later.approve(body), "linear_changed")
    assert issue[field] == value and len(later.service.posts) == 1
    assert not later.read().sources and not later.service.documents

    preview = await later.preview()
    card = preview["card"]
    assert card[field] == value
    reviewed = {"revision": preview["revision"], "sync_findings": True,
                "title": card["title"], "description": card["description"]}
    issue["description"] = "Another change after review"
    refused(await later.approve(reviewed), "linear_changed")
    assert len(later.service.posts) == 1 and not later.service.documents
    issue["description"] = card["description"]
    assert (await later.approve(reviewed)).status_code == 200
    assert len(later.service.posts) == 1 and later.service.creates == 1


async def test_recheck_the_recovered_issue_before_applying_edits(later, monkeypatch):
    later.service.lose_issue_reply = True
    refused(await later.approve(await later.edits()), "linear_failed")
    body = {**await later.edits(), "title": "My new edit"}
    issue = later.service.issues[later.service.posts[0][1]["input"]["id"]]
    respond = later.service.respond

    def change_after_lookup(request):
        response = respond(request)
        if b"FactoryLinearIssues" in request.content:
            issue["title"] = "A teammate edited this during confirmation"
        return response

    monkeypatch.setattr(later.service, "respond", change_after_lookup)
    refused(await later.approve(body), "linear_changed")
    assert issue["title"] == "A teammate edited this during confirmation"
    assert len(later.service.posts) == 1 and not later.service.documents and not later.read().sources


@pytest.mark.parametrize("later", ["lost_plan"], indirect=True)
async def test_lost_plan_create_can_be_recovered_only_at_the_reserved_issue(later):
    (operation, args), = later.service.posts
    assert operation == "FactoryLinearCreate"
    reserved = args["input"]["id"]
    earlier = await later.edits()
    assert not later.read().sources and not later.service.documents
    project_id = UUID(later.read().project_id)
    with write_transaction(db_uri=later.target["db_uri"]) as db:
        db.get(Project, project_id).code_connections = [{"provider": "linear", "name": "other"}]
        db.get(FactoryProjectLinearTeam, project_id).connection_name = "other"
    original = later.service.issues.pop(reserved)
    refused(await later.web.get(later.path, headers=START), "linear_changed")
    refused(await later.approve(earlier), "linear_changed")
    assert len(later.service.posts) == 1 and not later.service.documents
    later.service.issues[reserved] = original
    assert (await later.preview())["card"]["title"] == original["title"]
    result = await later.approve(await later.edits())
    assert result.status_code == 200 and result.json()["source"]["ref"] == original["identifier"]
    assert [op for op, _ in later.service.posts] == ["FactoryLinearCreate", "FactoryLinearUpdate"]
    assert later.service.posts[1][1]["id"] == reserved
    assert findings_sync.status(**later.target).destination.issue_id == reserved


@pytest.mark.parametrize("change", ["viewer", "issue", "team_id", "team_before_publish"])
async def test_changed_destination_at_sync_keeps_link_and_findings_private(later, monkeypatch, change):
    respond = later.service.respond

    def switch_destination(request):
        response = respond(request)
        if later.service.posts:
            issue = later.service.issues[later.service.posts[0][1]["input"]["id"]]
            if change == "viewer":
                later.service.viewer = "another"
            elif change == "issue":
                issue["id"] = str(uuid4())
            elif change == "team_id" or b"FactoryFindingsDocument" in request.content:
                issue["team"]["id"] = "replacement"
        return response

    monkeypatch.setattr(later.service, "respond", switch_destination)
    body = await later.edits()
    result = await later.approve(body)
    assert result.status_code == 200 and not result.json()["findings_sync_started"]
    assert later.read().sources[0].ref == result.json()["source"]["ref"]
    refused(await later.approve(body), "not_allowed")
    later.findings.reconcile()
    assert len(later.service.posts) == 1 and not later.service.documents


async def test_lost_findings_response_keeps_the_ticket_and_resumes_the_same_document(later):
    later.service.drop_reply = True
    result = await later.approve(await later.edits())
    assert result.status_code == 200 and not result.json()["findings_sync_started"]
    assert later.read().sources[0].ref == result.json()["source"]["ref"]
    assert findings_sync.status(**later.target).state == "unavailable"
    later.findings.reconcile()
    assert findings_sync.status(**later.target).state == "synced"
    assert len(later.service.posts) == later.service.creates == 1


async def test_persisted_team_blocks_a_first_findings_publish_on_retry(later, monkeypatch):
    """A transient read failure preserves the pending grant. A reused team key cannot inherit it."""
    respond = later.service.respond

    def offline(request):
        if b"FactoryFindingsDocument" in request.content:
            return httpx.Response(502)
        return respond(request)

    with monkeypatch.context() as patch:
        patch.setattr(later.service, "respond", offline)
        result = await later.approve(await later.edits())
    assert result.status_code == 200 and not result.json()["findings_sync_started"]
    state = findings_sync.status(**later.target)
    assert state.state == "unavailable" and not later.service.documents
    later.service.issues[state.destination.issue_id]["team"]["id"] = "replacement"
    later.findings.reconcile()
    assert not later.service.documents and not later.service.create_ids
    assert findings_sync.status(**later.target).error == "destination_changed"


async def test_persisted_team_blocks_conflict_publication_after_stop_and_resume(later):
    later.findings.write("Shared text")
    created = await later.approve(await later.edits())
    assert created.json()["findings_sync_started"]
    path = later.path.removesuffix("linear-ticket") + "findings-sync"
    shown = (await later.web.get(path, headers=START)).json()["destination"]
    assert set(shown) == {"issue_id", "viewer_id", "workspace_id", "owner_user_id", "project_id",
                          "work_item_id", "page_id", "ticket", "ticket_url", "team", "connection"}
    for enabled, expected in [(False, "stopped"), (True, "synced")]:
        response = await later.web.put(path, headers=START, json={"enabled": enabled, "destination": shown})
        assert response.status_code == 200 and response.json()["state"] == expected
    document, = later.service.documents.values()
    later.findings.write("Local edit")
    document["content"] = "Remote edit"
    later.findings.reconcile()
    clash = findings_sync.status(**later.target)
    assert clash.state == "conflict"
    later.service.issues[shown["issue_id"]]["team"]["id"] = "replacement"
    refused = await later.web.post(path + "/resolve", headers=START, json={
        "action": "apply", "destination": shown,
        "conflict_version": clash.conflict_version, "common_version": clash.common_version,
    })
    assert refused.status_code == 409 and refused.json()["detail"] == "destination_changed"
    assert document["content"] == "Remote edit" and later.service.writes == 0
