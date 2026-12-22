"""Follow an owned Library page through consent, edits on either side, a conflict, and a lost response."""

import asyncio
import json
from dataclasses import dataclass
from uuid import UUID, uuid4

import httpx
import pytest

from cowork import app_secret
from cowork.coding.integrations import DeveloperIntegrationService
from cowork.factory import findings_sync as sync
from cowork.factory import library, linear_provider
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory import findings_sync_worker as workers
from cowork.factory.findings_document import findings_page_id
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.models import FactoryProjectLinearTeam, FactoryWorkItemRow
from cowork.factory.work_item_contracts import SourceLink, WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests._launch_handoff import PROOF
from tests.factory.test_linear_provider import LinearService


class DocumentService(LinearService):
    def __init__(self):
        super().__init__("Bearer local-test")
        self.documents = {}
        self.viewer = "reader"
        self.creates = 0
        self.writes = 0
        self.drop_reply = False
        self.issue(1)

    def respond(self, request):
        assert request.headers["Authorization"] == self.auth
        call = json.loads(request.content)
        op = call["query"].split()[1].split("(")[0]
        fields = call["variables"]
        if op == "FactoryDocumentViewer":
            data = {"viewer": {"id": self.viewer, "organization": {"id": "workspace"}}}
        elif op == "FactoryFindingsDocument":
            row = self.documents.get(fields["filter"]["id"]["eq"])
            data = {"documents": {"nodes": [row] if row else []}}
        elif op == "FactoryFindingsCreate":
            inp = fields["input"]
            assert inp["id"] not in self.documents
            assert inp["issueId"] in self.issues
            self.creates += 1
            self.documents[inp["id"]] = {
                "id": inp["id"], "issue": {"id": inp["issueId"]}, "url": "https://linear.app/example/doc/findings",
                "trashed": False, "archivedAt": None, "content": inp["content"],
            }
            if self.drop_reply:
                self.drop_reply = False
                return httpx.Response(502, text="Response lost")
            data = {"documentCreate": {"success": True}}
        elif op == "FactoryFindingsUpdate":
            self.writes += 1
            self.documents[fields["id"]]["content"] = fields["input"]["content"]
            data = {"documentUpdate": {"success": True}}
        else:
            return super().respond(request)
        return httpx.Response(200, json={"data": data})


@dataclass
class World:
    db_uri: str
    item_id: str
    service: DocumentService

    @property
    def page(self):
        return findings_page_id(self.item_id)

    @property
    def target(self):
        return dict(db_uri=self.db_uri, owner_user_id="owner", work_item_id=self.item_id)

    def read(self):
        return library.get_page(db_uri=self.db_uri, owner_user_id="owner", page_id=self.page)

    def write(self, body):
        library.save_page_version(db_uri=self.db_uri, owner_user_id="owner", page_id=self.page,
                                  base_version=self.read().version, save_id=str(uuid4()), markdown=body, summary=None)

    def reconcile(self):
        sync.reconcile_page(db_uri=self.db_uri, owner_user_id="owner", page_id=self.page)

    def allow(self):
        return sync.set_consent(**self.target, shown=sync.status(**self.target).destination, enabled=True)


@pytest.fixture
def world(factory_home, factory_work_item_project, monkeypatch):
    project_id = UUID(factory_work_item_project)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Project, project_id).code_connections = [{"provider": "linear", "name": "tracker"}]
        db.add(FactoryProjectLinearTeam(project_id=project_id, connection_name="tracker", team_key="ENG"))
    service = DocumentService()

    def adapter(scope):
        integration = DeveloperIntegrationService(scope, transport=httpx.MockTransport(service.respond))
        monkeypatch.setattr(integration.connections, "runtime_fields", lambda *_: {"access_token": "local-test"})
        return integration

    monkeypatch.setattr(linear_provider, "DeveloperIntegrationService", adapter)
    issue = next(iter(service.issues.values()))
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=str(project_id),
                            item=WorkItemCreate(title="Sync", sources=[
                                SourceLink(provider="linear", ref=issue["identifier"], url=issue["url"]),
                            ]))
    return World(factory_home.db_uri, item.id, service)


def test_consent_lost_response_and_local_recovery(world):
    assert sync.status(**world.target).state == "needs_consent"
    world.reconcile()
    assert world.service.creates == 0
    world.service.drop_reply = True
    assert world.allow().state == "unavailable"
    for page_id in workers.due_pages(db_uri=world.db_uri, owner="owner", recover=True):
        sync.reconcile_page(db_uri=world.db_uri, owner_user_id="owner", page_id=page_id)
    assert sync.status(**world.target).state == "synced"
    assert world.service.creates == 1
    doc = next(iter(world.service.documents.values()))
    world.write("A Library edit")
    world.reconcile()
    assert doc["content"] == "A Library edit"
    doc["content"] = "A Linear edit"
    world.reconcile()
    assert world.read().body_markdown == "A Linear edit"
    assert world.service.writes == 1
    assert library.outside_edit_in_own_folder(db_uri=world.db_uri, page_id=world.page, version=world.read().version)
    world.write("Explicit edit from the desktop")
    assert not library.outside_edit_in_own_folder(db_uri=world.db_uri, page_id=world.page, version=world.read().version)


@pytest.mark.parametrize("apply", [False, True])
def test_competing_edits_keep_a_recoverable_version_and_reject_stale_clicks(world, apply):
    world.allow()
    doc = next(iter(world.service.documents.values()))
    world.write("local decision")
    doc["content"] = "remote decision"
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    assert world.read().body_markdown == "remote decision"
    old = library.get_page_version(db_uri=world.db_uri, owner_user_id="owner", page_id=world.page,
                                   version=state.conflict_version)
    assert old.body_markdown == "local decision"
    doc["content"] = "newer remote decision"
    with pytest.raises(LinearRefusal, match="conflict_changed"):
        sync.resolve_conflict(**world.target, local_version=state.conflict_version,
                              common_version=state.common_version, apply=apply, shown=state.destination)
    state = sync.status(**world.target)
    settled = sync.resolve_conflict(**world.target, local_version=state.conflict_version,
                                    common_version=state.common_version, apply=apply, shown=state.destination)
    assert settled.state == "synced"
    assert doc["content"] == ("local decision" if apply else "newer remote decision")
    assert world.read().body_markdown == doc["content"]


def test_applying_the_local_change_preserves_unrelated_linear_edits(world):
    world.write("## Decisions\nUse one attempt.\n\n## Review\nReview pending.\n")
    world.allow()
    remote = next(iter(world.service.documents.values()))
    world.write("## Decisions\nRetry twice.\n\n## Review\nReview pending.\n")
    remote["content"] = "## Decisions\nRetry once.\n\n## Review\nReview complete.\n"
    world.reconcile()
    clash = sync.status(**world.target)
    settled = sync.resolve_conflict(**world.target, local_version=clash.conflict_version,
                                    common_version=clash.common_version, apply=True, shown=clash.destination)
    assert settled.state == "synced"
    assert remote["content"] == world.read().body_markdown == "## Decisions\nRetry twice.\n\n## Review\nReview complete.\n"


def test_local_draft_from_before_a_linear_import_is_recoverable(world):
    initial = world.allow()
    doc = next(iter(world.service.documents.values()))
    doc["content"] = "newer remote finding"
    world.reconcile()
    saved = library.save_page_version(
        db_uri=world.db_uri, owner_user_id="owner", page_id=world.page, base_version=initial.common_version,
        save_id=str(uuid4()), markdown="my open draft", summary=None,
    )
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    assert state.conflict_version == saved.version
    assert state.last_synced_at is not None
    assert world.read().body_markdown == doc["content"] == "newer remote finding"
    assert world.service.writes == 0


def test_changed_account_and_changed_ticket_do_not_spend_consent(world):
    original = world.allow().destination
    world.write("private pending work")
    world.service.viewer = "different person"
    world.reconcile()
    assert sync.status(**world.target).state == "needs_consent"
    assert world.service.writes == 0
    with pytest.raises(LinearRefusal, match="destination_changed"):
        sync.set_consent(**world.target, enabled=True, shown=original)
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).sources = []
    assert sync.status(**world.target).state == "local"
    world.reconcile()
    assert world.service.writes == 0


def test_stop_preserves_the_local_copy_and_its_remote_id(world):
    first = world.allow()
    assert sync.set_consent(**world.target, enabled=False, shown=None).state == "stopped"
    world.write("while stopped")
    world.reconcile()
    assert world.service.writes == 0
    assert world.allow().document_url == first.document_url
    assert world.service.creates == 1
    assert world.service.writes == 1


@pytest.mark.usefixtures("handoff_held")
def test_only_the_signed_in_desktop_can_grant_the_exact_destination(world, library_api):
    url = f"/api/v1/factory/work-items/{world.item_id}/findings-sync"
    assert library_api.get(url).status_code in (401, 403)
    headers = {app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
    shown = library_api.get(url, headers=headers)
    assert shown.status_code == 200
    destination = shown.json()["destination"]
    assert library_api.put(url, json={"enabled": True, "destination": destination}).status_code in (401, 403)
    assert world.service.creates == 0
    wrong = {**destination, "project_id": str(uuid4())}
    assert library_api.put(url, headers=headers, json={"enabled": True, "destination": wrong}).status_code == 409
    assert world.service.creates == 0
    assert library_api.put(url, headers=headers, json={"enabled": True, "destination": destination}).json()["state"] == "synced"
    assert world.service.creates == 1


async def test_background_refreshes_on_open_and_sends_a_committed_local_edit(world, monkeypatch):
    world.allow()
    doc = next(iter(world.service.documents.values()))
    monkeypatch.setattr(workers, "SCAN_SECONDS", 0.02)
    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    worker = workers.FindingsSyncWorker(db_uri=world.db_uri)
    checks = []
    original = workers.reconcile_page

    def track(**kwargs):
        original(**kwargs)
        checks.append(kwargs["page_id"])

    monkeypatch.setattr(workers, "reconcile_page", track)
    task = asyncio.create_task(worker.run())

    async def until(predicate):
        async with asyncio.timeout(5):
            while not predicate():
                await asyncio.sleep(0.01)

    try:
        await until(lambda: len(checks) == 1)
        assert workers.due_pages(db_uri=world.db_uri, owner="owner") == {}
        doc["content"] = "changed in Linear"
        worker.page_opened(owner="owner", page_id=world.page)
        await until(lambda: len(checks) == 2)
        assert world.read().body_markdown == "changed in Linear"
        world.write("changed in the Library")
        await until(lambda: len(checks) == 3)
        assert doc["content"] == "changed in the Library"
        assert workers.due_pages(db_uri=world.db_uri, owner="owner") == {}
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
