"""Exercise the signed-in page routes, their initial grant and the shared reconciliation worker."""

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest

from cowork import app_secret
from cowork.factory import findings_sync as sync
from cowork.factory import library, library_linear
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.findings_sync_worker import due_pages
from cowork.factory.library_contracts import SourcePageCreate, SourceText
from cowork.factory.library_files import store_pasted_image
from cowork.factory.library_intake import create_source_page
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_documents import DocumentBody
from cowork.factory.linear_library_provider import LibraryLinearIdentity, LibraryLinearTarget
from cowork.factory.models import FactoryProjectLinearTeam
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests._launch_handoff import PROOF


HEADERS = {app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}


class Provider:
    def __init__(self):
        self.issue = str(uuid4())
        self.project = str(uuid4())
        self.viewer = "viewer"
        self.documents = {}
        self.creates = []
        self.updates = []
        self.drop_create = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def search_targets(self, *, query):
        return [LibraryLinearTarget(kind=kind, ref=ref, id=ref, label=f"{kind} {query}",
                                    url=f"https://linear.app/example/{kind}/{ref}")
                for kind, ref in (("issue", self.issue), ("project", self.project))]

    def identify_target(self, *, kind, ref):
        target = next((t for t in self.search_targets(query="entry") if t.ref == ref and t.kind == kind), None)
        if target is None:
            raise LinearRefusal("out_of_scope")
        return LibraryLinearIdentity(**target.model_dump(), workspace_id="workspace", viewer_id=self.viewer)

    def create_document(self, *, document_id, issue_id, title, body):
        assert document_id not in self.documents
        self.creates.append((issue_id, title))
        self.documents[document_id] = body
        if self.drop_create:
            self.drop_create = False
            raise LinearRefusal("unavailable")
        return self.read_document(document_id=document_id, issue_id=issue_id)

    def read_document(self, *, document_id, issue_id):
        if document_id in self.documents:
            return DocumentBody(content=self.documents[document_id], url=f"https://linear.app/example/document/{document_id}")
        return None

    def update_document(self, *, document_id, issue_id, body):
        self.documents[document_id] = body
        self.updates.append(body)
        return self.read_document(document_id=document_id, issue_id=issue_id)


@pytest.fixture
def page_world(factory_home, factory_work_item_project, monkeypatch):
    project_id = UUID(factory_work_item_project)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Project, project_id).code_connections = [{"provider": "linear", "name": "tracker"}]
        db.add(FactoryProjectLinearTeam(project_id=project_id, connection_name="tracker", team_key="ENG"))
    service = Provider()
    monkeypatch.setattr(sync, "LibraryDocumentProvider", lambda **kwargs: service)
    saved = create_source_page(db_uri=factory_home.db_uri, owner_user_id="owner", page=SourcePageCreate(
        project_id=str(project_id), title="Design report", source=SourceText(type="text", markdown="Starting notes"),
    ))
    return factory_home.db_uri, saved.page_id, service


def _save(*, db_uri, page_id, text):
    page = library.get_page(db_uri=db_uri, owner_user_id="owner", page_id=page_id)
    return library.save_page_version(db_uri=db_uri, owner_user_id="owner", page_id=page_id,
                                     base_version=page.version, save_id=str(uuid4()), markdown=text, summary=None)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("kind", ["issue", "project"])
def test_preview_is_read_only_then_sync_both_directions_and_resolve(page_world, library_api, kind):
    uri, page, service = page_world
    url = f"/api/v1/factory/library/pages/{page}/linear-sync"
    choice = {"kind": kind, "ref": getattr(service, kind)}
    assert library_api.get(url, headers=HEADERS).json()["state"] == "local"
    assert library_api.get(url + "/targets", headers=HEADERS, params={"q": "report"}).json()["targets"][0]["label"] == "issue report"
    assert library_api.post(url + "/preview", json=choice).status_code in (401, 403)
    shown = library_api.post(url + "/preview", headers=HEADERS, json=choice).json()
    assert shown["version"] == 1 and shown["image_names"] == []
    assert library_api.post(url + "/confirm", json={"preview": shown}).status_code in (401, 403)
    edited = _save(db_uri=uri, page_id=page, text="Consent must name the displayed version")
    assert library_api.post(url + "/confirm", headers=HEADERS, json={"preview": shown}).json()["detail"] == "preview_changed"
    assert not due_pages(db_uri=uri, owner="owner", recover=True)
    assert not service.creates

    shown = library_api.post(url + "/preview", headers=HEADERS, json=choice).json()
    assert shown["version"] == edited.version
    write = library_api.post(url + "/confirm", headers=HEADERS, json={"preview": shown}).json()
    assert write["state"] == "synced" and write["document_url"]
    assert service.creates == [(choice["ref"], "Design report")]
    doc = next(iter(service.documents))
    assert service.documents[doc] == "Consent must name the displayed version"

    _save(db_uri=uri, page_id=page, text="Edited on the laptop")
    assert page in due_pages(db_uri=uri, owner="owner")
    assert library_api.post(url + "/retry", headers=HEADERS).json()["state"] == "synced"
    assert service.documents[doc] == "Edited on the laptop"
    _save(db_uri=uri, page_id=page, text="A recoverable local edit")
    service.documents[doc] = "A teammate edited in Linear"
    state = library_api.post(url + "/retry", headers=HEADERS).json()
    assert state["state"] == "conflict"
    assert library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).body_markdown == service.documents[doc]
    body = {**{k: state[k] for k in ("destination", "common_version", "conflict_version")}, "action": "discard"}
    assert library_api.post(url + "/resolve", headers=HEADERS, json=body).json()["state"] == "synced"


@pytest.mark.usefixtures("handoff_held")
def test_approved_snapshot_survives_a_lost_response_without_duplicate_creation(page_world, library_api):
    uri, page, provider = page_world
    url = f"/api/v1/factory/library/pages/{page}/linear-sync"
    choice = {"kind": "issue", "ref": provider.issue}
    preview = library_api.post(url + "/preview", headers=HEADERS, json=choice).json()
    provider.viewer = "switched account"
    assert library_api.post(url + "/confirm", headers=HEADERS, json={"preview": preview}).status_code == 409
    assert not provider.creates
    provider.viewer = "viewer"
    provider.drop_create = True
    assert library_api.post(url + "/confirm", headers=HEADERS, json={"preview": preview}).json()["state"] == "unavailable"
    _save(db_uri=uri, page_id=page, text="One edit after the uncertain response")
    assert library_api.post(url + "/retry", headers=HEADERS).json()["state"] == "synced"
    assert len(provider.creates) == 1 and provider.updates == ["One edit after the uncertain response"]


def test_confirm_revalidates_the_first_version_after_the_grant_is_committed(page_world, monkeypatch):
    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    preview = library_linear.preview(**args, choice=library_linear.TargetChoice(kind="issue", ref=provider.issue))
    run = sync._run

    def raced(db_uri, target, transport):
        _save(db_uri=uri, page_id=page, text="Changed after the click")
        run(db_uri, target, transport)

    monkeypatch.setattr(sync, "_run", raced)
    with pytest.raises(LinearRefusal, match="preview_changed"):
        library_linear.confirm(**args, shown=preview)
    assert not provider.creates
    assert not due_pages(db_uri=uri, owner="owner", recover=True)


def test_concurrent_confirmations_create_only_one_document(page_world):
    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    preview = library_linear.preview(**args, choice=library_linear.TargetChoice(kind="issue", ref=provider.issue))
    with ThreadPoolExecutor(max_workers=2) as executor:
        states = list(executor.map(lambda _: library_linear.confirm(**args, shown=preview), range(2)))
    assert [state.state for state in states] == ["synced", "synced"]
    assert len(provider.creates) == 1


def test_image_bytes_bind_approval_and_retries_reuse_the_first_asset(page_world, monkeypatch, factory_home):
    from tests.factory.test_library_pasted_images import PNG, OTHER_PNG

    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    image = store_pasted_image(db_uri=uri, owner_user_id="owner", page_id=page, data=PNG)
    markdown = f"Notes\n\n![Diagram]({image.link})"
    _save(db_uri=uri, page_id=page, text=markdown)
    choice = library_linear.TargetChoice(kind="project", ref=provider.project)
    preview = library_linear.preview(**args, choice=choice)
    assert preview.image_count == 1 and preview.image_names == [image.path]
    (disk_image,) = factory_home.home.rglob(image.path.split("/")[-1])
    disk_image.write_bytes(OTHER_PNG)
    with pytest.raises(LinearRefusal, match="preview_changed"):
        library_linear.confirm(**args, shown=preview)
    assert not provider.creates

    asset = "https://uploads.linear.app/fixture/image.png"
    sent = []

    def upload(*, provider, name, media_type, data):
        sent.append((name, media_type, data))
        return asset

    monkeypatch.setattr(sync, "upload_image", upload)
    updated = library_linear.preview(**args, choice=choice)
    assert updated.version == preview.version and updated.image_digest != preview.image_digest
    provider.drop_create = True
    assert library_linear.confirm(**args, shown=updated).state == "unavailable"
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    doc = next(iter(provider.documents))
    assert asset in provider.documents[doc] and image.link not in provider.documents[doc]
    assert len(sent) == 1 and sent[0][2] == OTHER_PNG
    assert library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).body_markdown == markdown
    _save(db_uri=uri, page_id=page, text=markdown + "\nLocal edits after the image")
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    assert len(sent) == 1 and provider.documents[doc].endswith("Local edits after the image")
    provider.documents[doc] += "\nUpdated in Linear"
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    restored = library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).body_markdown
    assert image.link in restored and asset not in restored and restored.endswith("Updated in Linear")


@pytest.mark.usefixtures("handoff_held")
def test_first_open_of_folder_row_previews_only_its_referenced_images(
    page_world, library_api, factory_work_item_project, tmp_path, monkeypatch,
):
    from cowork.factory.library_folder import list_project_library_folder
    from tests.factory.conftest import _set_folder
    from tests.factory.test_library_pasted_images import PNG

    uri, _, provider = page_world
    notes = tmp_path / "notes"
    reports = notes / "reports"
    images = notes / "images"
    reports.mkdir(parents=True)
    images.mkdir()
    for name in ("diagram.png", "unrelated.png"):
        (images / name).write_bytes(PNG)
    # Both reports are on disk before the Library's first scan.
    for name in ("target", "other"):
        (reports / f"{name}.md").write_text(f"# {name}\n\n![Diagram](../images/diagram.png)\n")
    _set_folder(db_uri=uri, project_id=factory_work_item_project, folder=notes)
    list_project_library_folder(db_uri=uri, project_id=UUID(factory_work_item_project), owner_user_id="owner")
    pages = library_api.get("/api/v1/factory/library/pages", params={"project_id": factory_work_item_project}).json()["pages"]
    listed = next(p for p in pages if p["path"] == "reports/target.md")
    assert listed["head_version"] == 0
    page = listed["page_id"]
    url = f"/api/v1/factory/library/pages/{page}/linear-sync"
    choice = {"kind": "issue", "ref": provider.issue}
    preview = library_api.post(url + "/preview", headers=HEADERS, json=choice).json()
    assert (preview["version"], preview["title"], preview["image_names"]) == (1, "target", ["images/diagram.png"])
    assert not provider.creates and not due_pages(db_uri=uri, owner="owner")
    calls = []
    def upload(*, provider, name, media_type, data):
        calls.append(name)
        return "https://uploads.linear.app/fixture/diagram.png"
    monkeypatch.setattr(sync, "upload_image", upload)
    result = library_api.post(url + "/confirm", headers=HEADERS, json={"preview": preview})
    assert result.json()["state"] == "synced"
    assert calls == ["diagram.png"]
    published = next(iter(provider.documents.values()))
    assert "uploads.linear.app" in published and "unrelated" not in published

    class ReaderWorker:
        def page_opened(self, *, owner, page_id):
            sync.reconcile_page(db_uri=uri, owner_user_id=owner, page_id=page_id)

    monkeypatch.setattr(library_api.app.state, "findings_sync_worker", ReaderWorker(), raising=False)
    doc = next(iter(provider.documents))
    provider.documents[doc] += "\nremote edit"
    assert library_api.get(f"/api/v1/factory/library/pages/{page}").status_code == 200
    assert (reports / "target.md").read_text().endswith("remote edit")


@pytest.mark.parametrize("clash", [False, True])
def test_imported_edit_cannot_select_an_unshared_local_image(page_world, monkeypatch, clash):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    image = store_pasted_image(db_uri=uri, owner_user_id="owner", page_id=page, data=PNG)
    shown = library_linear.preview(**args, choice=library_linear.TargetChoice(kind="issue", ref=provider.issue))
    assert library_linear.confirm(**args, shown=shown).state == "synced"
    doc = next(iter(provider.documents))
    if clash:
        _save(db_uri=uri, page_id=page, text="A local opening\n\nStarting notes")
    provider.documents[doc] += f"\n\n![Chart]({image.link})"
    monkeypatch.setattr(sync, "upload_image", lambda **_: pytest.fail("an incoming link selected a local image"))
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    if clash:
        state = library_linear.status(**args)
        assert state.state == "conflict"
        library_linear.resolve(**args, shown=state.destination, action="apply",
                               common_version=state.common_version, conflict_version=state.conflict_version)
    local = library.get_page(db_uri=uri, owner_user_id="owner", page_id=page)
    assert image.link not in local.body_markdown
    _save(db_uri=uri, page_id=page, text=local.body_markdown + "\nReviewed")
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    assert provider.documents[doc].endswith("Reviewed")


def test_wrong_reader_and_changed_account_never_send_pending_edits(page_world):
    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    shown = library_linear.preview(**args, choice=library_linear.TargetChoice(kind="project", ref=provider.project))
    with pytest.raises(library.LibraryError, match="not_found"):
        library_linear.confirm(db_uri=uri, owner="other", page_id=page, shown=shown)
    assert not provider.creates
    linked = library_linear.confirm(**args, shown=shown)
    _save(db_uri=uri, page_id=page, text="Only the approved account may send this")
    provider.viewer = "other viewer"
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    held = library_linear.status(**args)
    assert (held.state, held.document_url, held.error) == ("unavailable", linked.document_url, "destination_changed")
    assert not provider.updates
    provider.viewer = "viewer"
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    assert provider.updates == ["Only the approved account may send this"] and len(provider.creates) == 1


@pytest.mark.usefixtures("handoff_held")
async def test_polling_an_idle_reader_pulls_a_later_remote_edit(page_world, library_api, monkeypatch):
    import asyncio
    from datetime import UTC, datetime, timedelta

    from cowork.factory import findings_sync_worker as workers
    from cowork.factory.models import FindingsSyncRow

    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    route = f"/api/v1/factory/library/pages/{page}/linear-sync"
    worker = workers.FindingsSyncWorker(db_uri=uri)
    monkeypatch.setattr(library_api.app.state, "findings_sync_worker", worker, raising=False)
    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    reconciled = asyncio.Event()
    def observed(**kwargs):
        sync.reconcile_page(**kwargs)
        worker.loop.call_soon_threadsafe(reconciled.set)
    monkeypatch.setattr(workers, "reconcile_page", observed)

    # An open but unlinked page and a freshly confirmed page schedule no extra requests.
    assert library_api.get(route, headers=HEADERS).json()["state"] == "local"
    shown = library_linear.preview(**args, choice=library_linear.TargetChoice(kind="issue", ref=provider.issue))
    confirmed = library_linear.confirm(**args, shown=shown)
    assert library_api.get(route, headers=HEADERS).json()["common_version"] == confirmed.common_version
    await asyncio.sleep(0)
    assert not worker.opened

    task = asyncio.create_task(worker.run())
    try:
        # Finish the startup check first. The remote edit must arrive while the reader is idle.
        await asyncio.wait_for(reconciled.wait(), 5)
        reconciled.clear()
        doc = next(iter(provider.documents))
        provider.documents[doc] = "Changed by a teammate while the page stayed open"
        with write_transaction(db_uri=uri) as db:
            db.get(FindingsSyncRow, (page, provider.issue)).last_synced_at = datetime.now(UTC) - timedelta(minutes=1)
        assert due_pages(db_uri=uri, owner="owner") == {}
        assert library_api.get(route, headers=HEADERS).json()["common_version"] == confirmed.common_version
        await asyncio.wait_for(reconciled.wait(), 5)
        state = library_api.get(route, headers=HEADERS).json()
        assert state["common_version"] > confirmed.common_version
        assert library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).body_markdown == provider.documents[doc]
        assert not provider.updates
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
