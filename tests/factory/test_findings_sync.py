"""Follow an owned Library page through consent, edits on either side, a conflict, and a lost response."""

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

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
from cowork.factory.models import FactoryProjectLinearTeam, FactoryWorkItemRow, FindingsSyncRow
from cowork.factory.work_item_contracts import SourceLink, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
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
        self.create_ids = []
        self.read_ids = []
        self.null_nodes_for = None
        self.hide_id = None
        self.hide_once = None
        self.writes = 0
        self.drop_reply = False
        self.hide_reserved = False
        self.serialize = lambda body: body
        self.after_write = lambda row: None
        self.acknowledgement = dict.copy
        self.issue(1)

    def respond(self, request):
        assert request.headers["Authorization"] == self.auth
        call = json.loads(request.content)
        op = call["query"].split()[1].split("(")[0]
        fields = call["variables"]
        if op == "FactoryDocumentViewer":
            data = {"viewer": {"id": self.viewer, "organization": {"id": "workspace"}}}
        elif op == "FactoryFindingsDocument":
            document_id = fields["filter"]["id"]["eq"]
            self.read_ids.append(document_id)
            row = self.documents.get(document_id)
            hidden = self.hide_reserved or document_id in (self.hide_id, self.hide_once)
            if document_id == self.hide_once:
                self.hide_once = None
            nodes = [row] if row and not hidden else []
            data = {"documents": {"nodes": None if document_id == self.null_nodes_for else nodes}}
        elif op == "FactoryFindingsCreate":
            inp = fields["input"]
            self.create_ids.append(inp["id"])
            hidden = self.hide_reserved or inp["id"] == self.hide_id
            if UUID(inp["id"]).version != 4 or (hidden and inp["id"] in self.documents):
                return httpx.Response(200, json={"data": {"documentCreate": {"success": False}}})
            assert inp["id"] not in self.documents
            assert inp["issueId"] in self.issues
            self.creates += 1
            self.documents[inp["id"]] = {
                "id": inp["id"], "issue": {"id": inp["issueId"]}, "url": "https://linear.app/example/doc/findings",
                "trashed": False, "archivedAt": None, "content": self.serialize(inp["content"]),
            }
            row = self.documents[inp["id"]]
            mutation = "documentCreate"
        elif op == "FactoryFindingsUpdate":
            self.writes += 1
            row = self.documents[fields["id"]]
            row["content"] = self.serialize(fields["input"]["content"])
            mutation = "documentUpdate"
        else:
            return super().respond(request)
        if op in {"FactoryFindingsCreate", "FactoryFindingsUpdate"}:
            response = {"success": True}
            if "document {" in call["query"]:
                response["document"] = self.acknowledgement(row)
            self.after_write(row)
            if self.drop_reply:
                self.drop_reply = False
                return httpx.Response(502, text="Response lost")
            data = {mutation: response}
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


def _legacy_id(target: sync.SyncTarget) -> str:
    return str(uuid5(NAMESPACE_URL, f"https://linear.app/{target.workspace_id}/"
                     f"issue/{target.issue_id}/factory-findings/{target.page_id}"))


def _unconfirmed_v5(*, world: World, landed: bool = False) -> str:
    """An older client's first publish failed or lost its response before restart."""
    target = sync.status(**world.target).destination
    original = _legacy_id(target)
    page = world.read()
    with write_transaction(db_uri=world.db_uri) as db:
        db.add(FindingsSyncRow(page_id=world.page, issue_id=target.issue_id, document_id=original, enabled=True,
                               destination=target.model_dump(), pending_version=page.version, last_error="linear_failed"))
    if landed:
        world.service.documents[original] = {
            "id": original, "issue": {"id": target.issue_id}, "url": "https://linear.app/example/doc/findings",
            "trashed": False, "archivedAt": None, "content": page.body_markdown,
        }
    return original


def _readopt(*, world: World) -> None:
    # Deleting and re-adopting the same local page loses its sync grant.
    target = sync.status(**world.target).destination
    with write_transaction(db_uri=world.db_uri) as db:
        db.delete(db.get(FindingsSyncRow, (world.page, target.issue_id)))
    assert sync.status(**world.target).state == "needs_consent"
    assert world.allow().state == "synced"


def test_findings_creates_one_v4_document_and_readopts_it(world):
    assert world.allow().state == "synced"
    document_id, = world.service.documents
    _readopt(world=world)
    assert world.service.create_ids == [document_id]
    assert world.service.documents[document_id]["content"] == world.read().body_markdown


@pytest.mark.parametrize("reapprove", [False, True], ids=["restart", "re-consent"])
def test_failed_v5_publish_recovers_with_one_v4_document(world, reapprove):
    _unconfirmed_v5(world=world)
    if reapprove:
        assert sync.set_consent(**world.target, enabled=False, shown=None).state == "stopped"
        world.reconcile()
        assert not world.service.create_ids
        world.allow()
    else:
        assert workers.due_pages(db_uri=world.db_uri, owner="owner", recover=True) == {world.page: "linear_failed"}
        world.reconcile()
    assert sync.status(**world.target).state == "pending"
    assert workers.due_pages(db_uri=world.db_uri, owner="owner") == {world.page: None}
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    document_id, = world.service.documents
    assert UUID(document_id).version == 4
    world.reconcile()
    assert world.service.create_ids == [document_id]
    assert world.service.documents[document_id]["content"] == world.read().body_markdown


def test_a_legacy_document_hidden_for_the_whole_first_pass_is_found_before_creation(world):
    original = _unconfirmed_v5(world=world, landed=True)
    world.service.hide_id = original
    world.reconcile()
    assert not world.service.create_ids
    assert sync.status(**world.target).state == "pending"
    world.service.hide_id = None
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    assert list(world.service.documents) == [original]
    assert not world.service.create_ids


@pytest.mark.parametrize("delayed", [False, True])
def test_existing_v5_is_readopted_and_never_replaced_when_it_goes_missing(world, delayed):
    original = _unconfirmed_v5(world=world, landed=True)
    if delayed:
        world.service.hide_once = original
    world.service.documents[original]["content"] = "A teammate edited the original."
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    assert world.read().body_markdown == "A teammate edited the original."
    _readopt(world=world)
    world.service.read_ids.clear()
    world.service.hide_reserved = True
    world.reconcile()
    missing = sync.status(**world.target)
    assert (missing.state, missing.error) == ("unavailable", "document_unavailable")
    assert world.service.read_ids == [original]
    assert not world.service.create_ids
    assert world.service.writes == 0


@pytest.mark.parametrize("failed_lookup", ["legacy", "current"])
def test_null_document_nodes_do_not_release_an_unconfirmed_v5_reservation(world, failed_lookup):
    original = _unconfirmed_v5(world=world)
    pending = world.read().version
    world.service.null_nodes_for = original if failed_lookup == "legacy" else str(UUID(original, version=4))
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "unavailable"
    assert not world.service.create_ids
    with write_transaction(db_uri=world.db_uri) as db:
        row = db.get(FindingsSyncRow, (world.page, state.destination.issue_id))
        assert (row.document_id, row.pending_version) == (original, pending)


def test_a_changed_reservation_during_recovery_blocks_the_write(world, monkeypatch):
    original = _unconfirmed_v5(world=world)
    changed = str(uuid4())
    read = sync.DocumentProvider.read_document

    def replace_during_read(provider, *, issue_id, document_id):
        if document_id == original:
            with write_transaction(db_uri=world.db_uri) as db:
                db.get(FindingsSyncRow, (world.page, issue_id)).document_id = changed
        return read(provider, issue_id=issue_id, document_id=document_id)

    monkeypatch.setattr(sync.DocumentProvider, "read_document", replace_during_read)
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "unavailable"
    assert not world.service.create_ids
    with write_transaction(db_uri=world.db_uri) as db:
        assert db.get(FindingsSyncRow, (world.page, state.destination.issue_id)).document_id == changed


def test_retry_keeps_the_v4_reservation_when_a_lost_create_is_hidden(world):
    world.service.drop_reply = True
    target = world.allow().destination
    document_id, = world.service.documents
    legacy_id = _legacy_id(target)
    world.service.documents[legacy_id] = dict(world.service.documents[document_id], id=legacy_id, content="Older document")
    world.service.hide_id = document_id
    world.allow()
    assert world.service.create_ids == [document_id, document_id]
    world.service.hide_id = None
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    assert world.read().body_markdown != "Older document"


def test_recovery_does_not_confirm_the_old_pending_version_against_a_different_document(world):
    original = _unconfirmed_v5(world=world)
    current = str(UUID(original, version=4))
    target = sync.status(**world.target).destination
    world.service.documents[current] = {
        "id": current, "issue": {"id": target.issue_id}, "url": "https://linear.app/example/doc/findings",
        "trashed": False, "archivedAt": None, "content": "Existing remote text.",
    }
    local = world.read().version
    world.reconcile()
    state = sync.status(**world.target)
    assert (state.state, state.conflict_version) == ("conflict", local)
    assert world.read().body_markdown == "Existing remote text."
    assert not world.service.create_ids
    assert world.service.writes == 0


@pytest.mark.parametrize("renew", [False, True], ids=["retry", "stop-edit-allow"])
@pytest.mark.parametrize("refusal", ["explicit", "before-send"])
def test_first_publication_retries_the_corrected_version_at_the_reserved_id(world, monkeypatch, renew, refusal):
    writes = []
    original = world.service.respond

    def reject_once(request):
        payload = json.loads(request.content)
        if "mutation FactoryFindingsCreate" in payload["query"]:
            sent = payload["variables"]["input"]
            writes.append((sent["id"], sent["content"]))
            if len(writes) == 1:
                if refusal == "before-send":
                    raise LinearRefusal("linear_failed")
                return httpx.Response(200, json={"data": {"documentCreate": {"success": False}}})
        return original(request)

    monkeypatch.setattr(world.service, "respond", reject_once)
    world.write("Withdrawn text.")
    assert world.allow().state == "unavailable"
    if renew:
        sync.set_consent(**world.target, enabled=False, shown=None)
    world.write("Corrected text.")
    if renew:
        world.allow()
    else:
        world.reconcile()
    assert sync.status(**world.target).state == "synced"
    doc_id, = world.service.documents
    assert writes == [(doc_id, "Withdrawn text."), (doc_id, "Corrected text.")]
    assert world.service.documents[doc_id]["content"] == "Corrected text."


def test_rejected_duplicate_create_does_not_prove_ancestry_on_readoption(world):
    world.write("Published.")
    target = world.allow().destination
    with write_transaction(db_uri=world.db_uri) as db:
        db.delete(db.get(FindingsSyncRow, (world.page, target.issue_id)))
    world.write("Local work.")
    local = world.read().version
    doc, = world.service.documents.values()
    doc["content"] = "A teammate's work."
    world.service.hide_reserved = True
    assert world.allow().state == "unavailable"
    world.service.hide_reserved = False
    world.reconcile()
    state = sync.status(**world.target)
    assert (state.state, state.conflict_version) == ("conflict", local)
    assert world.read().body_markdown == doc["content"] == "A teammate's work."
    assert (world.service.creates, world.service.writes) == (1, 0)


def test_stage_save_keeps_plan_and_log_edits_from_linear_and_the_library(world, factory_work_item_project):
    world.allow()
    doc, = world.service.documents.values()
    doc["content"] = doc["content"].replace("## Signed plan", "## Signed plan\n\n> Confirmed in Linear.")
    world.reconcile()
    world.write(world.read().body_markdown + "\nAdded in the Library.\n")
    world.reconcile()
    current = world.read()
    assert "Confirmed in Linear." in current.body_markdown and "Added in the Library." in current.body_markdown

    join_work_item(**world.target, session_id="build")
    library.write_page(
        **world.target, project_id=factory_work_item_project, session_id="build", flow_agent="build",
        harness="anton", kind="findings", title=current.title, page_id=world.page, base_version=current.version,
        markdown="## Findings\n\n### Build\n\nVerified the export.\n",
    )
    world.reconcile()
    assert world.service.creates == 1
    assert doc["content"] == world.read().body_markdown
    assert "Confirmed in Linear." in doc["content"]
    assert "Added in the Library." in doc["content"]
    assert "Verified the export." in doc["content"]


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


@pytest.mark.parametrize("order", ["before", "after"])
def test_apply_preserves_an_adjacent_decision_changed_only_in_linear(world, order):
    lines = ["- Retry once.", "- Review pending."]
    if order == "before":
        lines.reverse()
    base = "## Decisions\n" + "\n".join(lines) + "\n"
    world.write(base)
    world.allow()
    remote, = world.service.documents.values()
    world.write(base.replace("once", "twice"))
    remote["content"] = base.replace("once", "three times").replace("pending", "approved")
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    sync.resolve_conflict(**world.target, local_version=state.conflict_version, common_version=state.common_version,
                          apply=True, shown=state.destination)
    assert world.read().body_markdown == remote["content"] == base.replace("once", "twice").replace("pending", "approved")


@pytest.mark.parametrize("published", [True, False], ids=["already-synced", "still-local"])
def test_stale_editor_cannot_erase_a_signed_plan_and_handoff(world, published):
    initial = world.read()
    world.allow()
    remote, = world.service.documents.values()
    item = get_work_item(**world.target)
    with write_transaction(db_uri=world.db_uri) as db:
        library.append_findings_handoff(
            session=db, item=item, stage="start_work", at=datetime.now(UTC), session_id="plan",
            handoff_id="handoff:plan", signed_plan="Only read the public list.", summary="Approved for Build.",
        )
    if published:
        world.reconcile()
    before = remote["content"]
    library.save_page_version(
        db_uri=world.db_uri, owner_user_id="owner", page_id=world.page, base_version=initial.version,
        save_id=str(uuid4()), markdown=initial.body_markdown.replace("## Decisions", "## Decisions\n\nKeep the retry."),
        summary=None,
    )
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    assert world.read().body_markdown == remote["content"] == before
    sync.resolve_conflict(**world.target, local_version=state.conflict_version, common_version=state.common_version,
                          apply=True, shown=state.destination)
    assert world.read().body_markdown == remote["content"]
    for line in ("Keep the retry.", "Only read the public list.", "Approved for Build."):
        assert remote["content"].count(line) == 1


def test_another_decision_with_the_same_text_is_not_the_applied_decision():
    assert sync._apply_local_edits("one\ntwo\n", "three\ntwo\n", "four\nthree\n") == "three\nthree\n"


def test_an_emptied_document_is_refused_before_it_counts_as_sent(world):
    world.allow()
    world.reconcile()
    writes = world.service.writes
    world.write("")
    world.reconcile()
    state = sync.status(**world.target)
    assert (state.state, state.error, world.service.writes) == ("unavailable", "empty_document", writes)
    with write_transaction(db_uri=world.db_uri) as db:
        assert sync.enabled_row(db, world.page).pending_version is None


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


def test_two_open_editors_save_from_the_same_base_before_the_first_conflict(world, monkeypatch):
    base = "Plan pending.\n\nBuild pending.\n\nReview pending.\n"
    world.write(base)
    initial = world.allow()
    document = next(iter(world.service.documents.values()))
    world.write(base.replace("Plan pending.", "Plan approved."))
    library.save_page_version(
        db_uri=world.db_uri, owner_user_id="owner", page_id=world.page, base_version=initial.common_version,
        save_id=str(uuid4()), markdown=base.replace("Build pending.", "Build passed."), summary=None,
    )
    document["content"] = base.replace("Review pending.", "Reviewed.")
    # Another save lands after the changes were composed and before the writer can install them.
    compose = sync._ConflictHistory.compose

    def save_again(history, db_uri, page_id):
        candidate = compose(history, db_uri, page_id)
        monkeypatch.setattr(sync._ConflictHistory, "compose", compose)
        world.write(world.read().body_markdown.replace("Build passed.", "Build verified."))
        return candidate

    monkeypatch.setattr(sync._ConflictHistory, "compose", save_again)
    world.reconcile()
    clash = sync.status(**world.target)
    assert clash.state == "conflict"
    assert world.read().body_markdown == document["content"]
    settled = sync.resolve_conflict(**world.target, local_version=clash.conflict_version,
                                    common_version=clash.common_version, apply=True, shown=clash.destination)
    assert settled.state == "synced"
    assert world.read().body_markdown == document["content"] == "Plan approved.\n\nBuild verified.\n\nReviewed.\n"


def test_two_local_saves_from_a_stale_editor_cannot_overwrite_an_imported_review(world):
    base = "Plan pending.\n\nBuild pending.\n\nReview pending.\n"
    world.write(base)
    initial = world.allow()
    document = next(iter(world.service.documents.values()))
    document["content"] = base.replace("Review pending.", "Reviewed.")
    world.reconcile()
    library.save_page_version(
        db_uri=world.db_uri, owner_user_id="owner", page_id=world.page, base_version=initial.common_version,
        save_id=str(uuid4()), markdown=base.replace("Plan pending.", "Plan approved."), summary=None,
    )
    world.write(world.read().body_markdown.replace("Build pending.", "Build passed."))
    world.reconcile()
    assert world.service.writes == 0
    assert document["content"] == world.read().body_markdown == base.replace("Review pending.", "Reviewed.")
    clash = sync.status(**world.target)
    assert clash.state == "conflict"
    settled = sync.resolve_conflict(**world.target, local_version=clash.conflict_version,
                                    common_version=clash.common_version, apply=True, shown=clash.destination)
    assert settled.state == "synced"
    assert document["content"] == "Plan approved.\n\nBuild passed.\n\nReviewed.\n"


@pytest.mark.parametrize("apply", [False, True])
def test_an_open_conflict_retains_later_local_saves_and_new_linear_edits(world, apply):
    base = "Decision pending.\n\nBuild pending.\n\nReview pending.\n\nEvidence pending.\n"
    world.write(base)
    initial = world.allow()
    document = next(iter(world.service.documents.values()))
    world.write(base.replace("Decision pending.", "Retry twice."))
    document["content"] = base.replace("Review pending.", "Reviewed by Alex.")
    world.reconcile()
    first = sync.status(**world.target)
    assert first.state == "conflict"

    # A second editor still has the original open. A third save builds on that stale draft.
    library.save_page_version(
        db_uri=world.db_uri, owner_user_id="owner", page_id=world.page, base_version=initial.common_version,
        save_id=str(uuid4()), markdown=base.replace("Build pending.", "Build passed."), summary=None,
    )
    world.write(world.read().body_markdown.replace("Build passed.", "Build passed on Mac."))
    world.reconcile()
    assert world.read().body_markdown == document["content"]
    second = sync.status(**world.target)

    # Save again from the visible Linear head while someone else updates Linear.
    world.write(world.read().body_markdown.replace("Evidence pending.", "Log attached."))
    document["content"] = document["content"].replace("Reviewed by Alex.", "Reviewed by Sam.")
    world.reconcile()
    current = sync.status(**world.target)
    assert current.state == "conflict"
    assert current.conflict_version != second.conflict_version != first.conflict_version
    assert world.read().body_markdown == document["content"]
    with pytest.raises(LinearRefusal, match="conflict_changed"):
        sync.resolve_conflict(**world.target, local_version=second.conflict_version,
                              common_version=second.common_version, apply=apply, shown=second.destination)
    assert world.read().version == current.common_version
    assert world.service.writes == 0

    remote = document["content"]
    result = sync.resolve_conflict(**world.target, local_version=current.conflict_version,
                                   common_version=current.common_version, apply=apply, shown=current.destination)
    assert result.state == "synced"
    expected = "Retry twice.\n\nBuild passed on Mac.\n\nReviewed by Sam.\n\nLog attached.\n"
    assert world.read().body_markdown == document["content"] == (expected if apply else remote)
    assert world.service.writes == int(apply)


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


def test_same_head_grant_changes_wake_the_card_but_unchanged_reads_do_not(world, monkeypatch):
    notifications = []
    notifier = sync.notifier_for(db_uri=world.db_uri)
    monkeypatch.setattr(notifier, "publish_state_change", lambda: notifications.append(True))
    world.allow()
    assert notifications
    world.write("Changed here.")
    notifications.clear()
    world.reconcile()
    assert notifications
    notifications.clear()
    world.reconcile()
    assert not notifications
    world.write("Another local edit.")
    remote, = world.service.documents.values()
    remote["content"] = "Changed there."
    world.reconcile()
    conflict = sync.status(**world.target)
    notifications.clear()
    sync.resolve_conflict(**world.target, local_version=conflict.conflict_version, common_version=conflict.common_version,
                          apply=False, shown=conflict.destination)
    assert notifications
    notifications.clear()
    sync.set_consent(**world.target, enabled=False, shown=None)
    assert notifications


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


@pytest.mark.parametrize("failed", [False, True])
async def test_open_during_a_sync_refreshes_again_after_the_inflight_read(world, monkeypatch, failed):
    world.allow()
    doc, = world.service.documents.values()
    monkeypatch.setattr(workers, "SCAN_SECONDS", 60)
    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    worker = workers.FindingsSyncWorker(db_uri=world.db_uri)
    read = asyncio.Event()
    scanned = asyncio.Event()
    release = asyncio.Event()
    deferred = asyncio.Event()
    refreshed = asyncio.Event()
    complete = workers.run_to_completion
    wait = worker.wake.wait
    reads = []

    async def hold_first_read(work):
        result = await complete(work)
        reads.append(world.read().body_markdown)
        if len(reads) == 1:
            read.set()
            await release.wait()
            if failed:
                raise OSError("Lost the reply after reading")
        else:
            refreshed.set()
        return result

    async def after_scan():
        if release.is_set():
            deferred.set()
        elif read.is_set():
            scanned.set()
        return await wait()

    monkeypatch.setattr(workers, "run_to_completion", hold_first_read)
    monkeypatch.setattr(worker.wake, "wait", after_scan)
    task = asyncio.create_task(worker.run())
    try:
        async with asyncio.timeout(5):
            await read.wait()
            doc["content"] = "Edited after the first read."
            worker.page_opened(owner="owner", page_id=world.page)
            worker.page_opened(owner="owner", page_id=world.page)
            # Let the scanner handle both opens before the first pass can finish.
            await scanned.wait()
            assert len(reads) == 1
            release.set()
            if failed:
                # A failed read waits for its retry time, even for a second open.
                await deferred.wait()
                assert len(reads) == 1 and world.page in worker.raised
                worker.next_retry[world.page] = worker.loop.time() - 1
                worker.wake.set()
            await refreshed.wait()
        assert len(reads) == 2 and reads[0] != reads[1] == doc["content"]
        assert not worker.opened
    finally:
        release.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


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


@pytest.mark.parametrize(("local", "canonical"), [
    ("[click](https://example.com)\n", "[click](<https://example.com>)\n"),
    ("| A | B |\n| --- | --- |\n| 1 | 2 |\n", "| A | B |\n| -- | -- |\n| 1 | 2 |\n"),
    ("List\n- first\n", "List\n\n* first\n"),
])
def test_linear_acknowledges_its_markdown_and_the_library_keeps_its_spelling(world, local, canonical):
    world.service.serialize = lambda body: body.replace(local, canonical)
    world.write(local)
    local_version = world.read().version
    assert world.allow().state == "synced"
    remote, = world.service.documents.values()
    assert remote["content"] == canonical
    assert (world.read().body_markdown, world.read().version) == (local, local_version)
    world.write(local + "Second pass.\n")
    world.reconcile()
    for _ in range(3):
        world.reconcile()
    assert sync.status(**world.target).state == "synced"
    assert remote["content"] == canonical + "Second pass.\n"
    assert (world.read().body_markdown, world.read().version) == (local + "Second pass.\n", local_version + 1)
    assert (world.service.creates, world.service.writes) == (1, 1)


def test_an_edit_after_the_mutation_is_distinct_from_what_the_mutation_confirmed(world):
    world.write("Local wording.")
    world.service.serialize = lambda body: body + "\n"
    world.service.after_write = lambda row: row.update(content=row["content"] + "Team change.")
    assert world.allow().state == "synced"
    assert world.read().body_markdown == "Local wording.\nTeam change."
    assert (world.service.creates, world.service.writes) == (1, 0)


@pytest.mark.parametrize("local_changed", [False, True])
def test_a_lost_create_response_recovers_the_sent_version_before_a_teammates_edit(world, local_changed):
    sent = "Decision A.\n\nReview pending.\n"
    world.write(sent)
    sent_version = world.read().version
    world.service.drop_reply = True
    assert world.allow().state == "unavailable"
    remote, = world.service.documents.values()
    remote["content"] += "\nTeam addition.\n"
    if local_changed:
        world.write(sent.replace("Decision A.", "Decision B."))
    world.reconcile()
    status = sync.status(**world.target)
    if local_changed:
        assert status.state == "conflict"
        status = sync.resolve_conflict(**world.target, apply=True, shown=status.destination,
                                       local_version=status.conflict_version, common_version=status.common_version)
    assert status.state == "synced"
    expected = ("Decision B." if local_changed else "Decision A.") + "\n\nReview pending.\n\nTeam addition.\n"
    assert world.read().body_markdown == remote["content"] == expected
    assert library.get_page_version(db_uri=world.db_uri, owner_user_id="owner", page_id=world.page,
                                    version=sent_version).body_markdown == sent
    assert (world.service.creates, world.service.writes) == (1, int(local_changed))


def test_a_lost_update_response_preserves_an_already_sent_insertion_and_a_teammates_next_line(world):
    original = "Plan.\n"
    world.write(original)
    world.allow()
    world.write(original + "My insertion.\n")
    world.service.drop_reply = True
    world.reconcile()
    assert sync.status(**world.target).state == "unavailable"
    remote, = world.service.documents.values()
    remote["content"] += "Their insertion.\n"
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    assert world.read().body_markdown == original + "My insertion.\nTheir insertion.\n"
    assert world.service.writes == 1


def test_a_lost_update_reply_does_not_overwrite_a_teammates_exact_revert(world):
    world.write("Base")
    world.allow()
    world.write("First edit")
    local = world.read().version
    world.service.drop_reply = True
    world.reconcile()
    remote, = world.service.documents.values()
    assert remote["content"] == "First edit"
    remote["content"] = "Base"
    world.reconcile()
    state = sync.status(**world.target)
    assert (state.state, state.conflict_version) == ("conflict", local)
    assert world.read().body_markdown == remote["content"] == "Base"
    assert world.service.writes == 1


def test_a_rejected_update_can_retry_against_an_unchanged_document(world, monkeypatch):
    world.allow()
    world.write("Updated.")
    original = world.service.respond

    def reject_once(request):
        if "mutation FactoryFindingsUpdate" in json.loads(request.content)["query"]:
            monkeypatch.setattr(world.service, "respond", original)
            return httpx.Response(200, json={"data": {"documentUpdate": {"success": False}}})
        return original(request)

    monkeypatch.setattr(world.service, "respond", reject_once)
    world.reconcile()
    assert sync.status(**world.target).state == "unavailable"
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    remote, = world.service.documents.values()
    assert remote["content"] == "Updated."
    assert world.service.writes == 1


@pytest.mark.parametrize(("receipt", "reason"), [
    (lambda row: {**row, "content": None}, "write_unconfirmed"),
    (lambda row: {**row, "issue": {"id": "different-issue"}}, "document_unavailable"),
])
def test_an_incomplete_or_unscoped_mutation_payload_cannot_confirm_the_write(world, receipt, reason):
    world.service.acknowledgement = receipt
    unavailable = world.allow()
    assert (unavailable.state, unavailable.error, unavailable.common_version) == ("unavailable", reason, None)
    remote, = world.service.documents.values()
    remote["content"] = "Changed before recovery."
    world.reconcile()
    assert sync.status(**world.target).state == "synced"
    assert world.read().body_markdown == remote["content"]
    assert (world.service.creates, world.service.writes) == (1, 0)


def test_an_unconfirmed_update_cannot_claim_an_independent_remote_edit_as_its_own(world):
    world.write("Title.\n\nConclusion.\n")
    world.allow()
    world.write("Local title.\n\nConclusion.\n")
    world.service.drop_reply = True
    world.service.after_write = lambda row: row.update(content="Title.\n\nRemote conclusion.\n")
    world.reconcile()
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    assert world.read().body_markdown == "Title.\n\nRemote conclusion.\n"
    retained = library.get_page_version(db_uri=world.db_uri, owner_user_id="owner", page_id=world.page,
                                        version=state.conflict_version)
    assert retained.body_markdown == "Local title.\n\nConclusion.\n"
    assert (world.service.creates, world.service.writes) == (1, 1)


def test_a_reserved_create_keeps_its_sent_version_while_the_new_document_is_not_yet_visible(world):
    world.write("Original title.\n\nReview.\n")
    world.service.drop_reply = True
    assert world.allow().state == "unavailable"
    remote, = world.service.documents.values()
    remote["content"] += "Remote addition.\n"
    world.write("Edited title.\n\nReview.\n")
    world.service.hide_reserved = True
    world.reconcile()
    assert sync.status(**world.target).state == "unavailable"
    world.service.hide_reserved = False
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    result = sync.resolve_conflict(**world.target, apply=True, shown=state.destination,
                                   local_version=state.conflict_version, common_version=state.common_version)
    assert result.state == "synced"
    assert world.read().body_markdown == remote["content"] == "Edited title.\n\nReview.\nRemote addition.\n"
    assert (world.service.creates, world.service.writes) == (1, 1)


def test_a_merge_of_the_findings_document_leaves_a_named_image_as_it_is_written(world):
    text = "A ![Chart][c] here.\n\nMiddle.\n\nEnd.\n\n[c]: https://o.example/a.png\n"
    world.write(text)
    world.allow()
    remote, = world.service.documents.values()
    for mine in ("Mine 1.", "Mine 2."):
        world.write(text.replace("Middle.", mine))
    remote["content"] = text.replace("End.", "Theirs.")
    world.reconcile()
    state = sync.status(**world.target)
    sync.resolve_conflict(**world.target, apply=True, shown=state.destination,
                          local_version=state.conflict_version, common_version=state.common_version)
    assert remote["content"] == text.replace("Middle.", "Mine 2.").replace("End.", "Theirs.")


def _listed(world: World):
    items = library.list_pages(db_uri=world.db_uri, owner_user_id="owner")
    item, = (item for item in items if item.page_id == world.page)
    assert world.read().linear_sync == item.linear_sync
    return item.linear_sync


def _name_ticket(world: World, number: int | None) -> None:
    """Point the work item at another ticket, or at none."""
    sources = []
    if number is not None:
        issue = next((issue for issue in world.service.issues.values() if issue["identifier"] == f"ENG-{number}"),
                     None) or world.service.issue(number)
        sources = [SourceLink(provider="linear", ref=issue["identifier"], url=issue["url"]).model_dump(mode="json")]
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).sources = sources


def _connect(world: World, *, connected: bool) -> None:
    with write_transaction(db_uri=world.db_uri) as db:
        project = db.get(Project, UUID(db.get(FactoryWorkItemRow, world.item_id).project_id))
        project.code_connections = [{"provider": "linear", "name": "tracker"}] if connected else []


def test_a_stopped_findings_document_says_so_while_linear_cannot_be_read(world):
    linked = world.allow()
    _connect(world, connected=False)
    offline = sync.status(**world.target)
    assert (offline.state, offline.document_url) == ("unavailable", linked.document_url) and offline.error
    stopped = sync.set_consent(**world.target, enabled=False, shown=None)
    assert sync.status(**world.target) == stopped
    assert (stopped.state, stopped.document_url, stopped.error) == ("stopped", linked.document_url, None)
    assert (_listed(world).state, _listed(world).last_synced_at) == ("stopped", stopped.last_synced_at)

    # The document went to the ticket the work item named before, so this one has none.
    _name_ticket(world, 2)
    other = sync.status(**world.target)
    assert (other.state, other.destination) == ("unavailable", None) and other.error
    assert _listed(world) is None

    # Nor does a sync approved in another project speak for the same ticket here.
    _name_ticket(world, 1)
    assert _listed(world).state == sync.status(**world.target).state == "stopped"
    with write_transaction(db_uri=world.db_uri) as db:
        row = db.get(FindingsSyncRow, (world.page, linked.destination.issue_id))
        row.destination = {**row.destination, "project_id": str(uuid4())}
    assert sync.status(**world.target).state == "unavailable" and _listed(world) is None


@pytest.mark.parametrize("declined", [False, True])
def test_a_findings_document_never_shared_stays_unavailable_while_linear_cannot_be_read(world, declined):
    if declined:
        shown = sync.status(**world.target).destination
        assert sync.set_consent(**world.target, enabled=False, shown=shown).state == "stopped"
    _connect(world, connected=False)
    state = sync.status(**world.target)
    assert (state.state, state.destination) == ("unavailable", None) and state.error
    assert _listed(world) is None


def test_the_present_tickets_stopped_sync_shows_past_a_running_one_for_another_ticket(world):
    linked = world.allow()
    sync.set_consent(**world.target, enabled=False, shown=None)
    _name_ticket(world, 2)
    assert world.allow().state == "synced"
    _name_ticket(world, 1)
    _connect(world, connected=False)
    state = sync.status(**world.target)
    assert (state.state, state.destination) == ("stopped", linked.destination)
    # The list reads the running row until the next pass ends it.
    assert _listed(world).state == "synced"
    _connect(world, connected=True)
    world.reconcile()
    assert _listed(world).state == sync.status(**world.target).state == "stopped"


def test_the_list_shows_a_findings_documents_sync_while_its_work_item_names_a_ticket(world):
    assert _listed(world) is None
    linked = world.allow()
    shown = _listed(world)
    assert (shown.state, shown.last_synced_at, shown.error, shown.error_image) == (
        "synced", linked.last_synced_at, None, None)
    world.write("Changed here.")
    assert _listed(world).state == sync.status(**world.target).state == "pending"
    _name_ticket(world, None)
    assert sync.status(**world.target).state == "local"
    assert _listed(world) is None
