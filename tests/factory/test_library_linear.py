"""Exercise the signed-in page routes, their initial grant and the shared reconciliation worker."""

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest

from cowork import app_secret
from cowork.factory import findings_sync as sync
from cowork.factory import library, library_linear
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.findings_sync_worker import due_pages
from cowork.factory.library_contracts import NameFolding, PageLinearSync, SourcePageCreate, SourceText
from cowork.factory.library_files import store_pasted_image
from cowork.factory.library_intake import create_source_page
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_documents import DocumentBody
from cowork.factory.linear_library_provider import LibraryLinearIdentity, LibraryLinearTarget
from cowork.factory.models import FactoryProjectLinearTeam, FindingsSyncRow
from cowork.factory.write_path import _engines_for, read_transaction, write_transaction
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
        self.drop_update = False
        self.respell = lambda body: body
        self.renamed = ""
        self.trashed = set()
        self.pasted = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def search_targets(self, *, query):
        return [LibraryLinearTarget(kind=kind, ref=ref, id=ref, label=f"{kind} {query}{self.renamed}",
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
        self.documents[document_id] = self.respell(body)
        if self.drop_create:
            self.drop_create = False
            raise LinearRefusal("unavailable")
        return self.read_document(document_id=document_id, issue_id=issue_id)

    def read_image(self, *, url, max_bytes):
        if url not in self.pasted:
            raise LinearRefusal("image_unavailable")
        return self.pasted[url]

    def read_document(self, *, document_id, issue_id):
        if document_id in self.trashed:
            raise LinearRefusal("document_unavailable")
        if document_id in self.documents:
            return DocumentBody(content=self.documents[document_id], url=f"https://linear.app/example/document/{document_id}")
        return None

    def update_document(self, *, document_id, issue_id, body):
        self.documents[document_id] = self.respell(body)
        self.updates.append(body)
        if self.drop_update:
            self.drop_update = False
            raise LinearRefusal("unavailable")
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


def _body(world):
    uri, page, _ = world
    return library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).body_markdown


def _args(world):
    uri, page, _ = world
    return {"db_uri": uri, "owner": "owner", "page_id": page}


def _sync(world):
    uri, page, _ = world
    sync.reconcile_page(db_uri=uri, owner_user_id="owner", page_id=page)
    return library_linear.status(**_args(world))


def _approve(world, *, kind="issue", ref=None):
    provider = world[2]
    choice = library_linear.TargetChoice(kind=kind, ref=ref or getattr(provider, kind))
    return library_linear.confirm(**_args(world), shown=library_linear.preview(**_args(world), choice=choice))


def _link(world, *, text=None, kind="issue"):
    uri, page, provider = world
    if text is not None:
        _save(db_uri=uri, page_id=page, text=text)
    assert _approve(world, kind=kind).state == "pending"
    state = _sync(world)
    assert state.state == "synced", state
    return state


def _shown(world):
    """The page's sync in the Library list, once the page read and the page's own status are seen to agree with it."""
    uri, page, _ = world
    item, = (item for item in library.list_pages(db_uri=uri, owner_user_id="owner") if item.page_id == page)
    assert library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).linear_sync == item.linear_sync
    state = library_linear.status(**_args(world))
    assert (item.linear_sync.model_dump() if item.linear_sync else None) == (
        None if state.state == "local" else state.model_dump(include=set(PageLinearSync.model_fields)))
    return item.linear_sync


def _row(world, *, ref):
    with read_transaction(db_uri=world[0]) as db:
        return db.get(FindingsSyncRow, (world[1], ref))


def _resolve(world, state, action):
    return library_linear.resolve(**_args(world), shown=state.destination, action=action,
                                  common_version=state.common_version, conflict_version=state.conflict_version)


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
    assert write["state"] == "pending" and not service.creates
    write = library_api.post(url + "/retry", headers=HEADERS).json()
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
    assert library_api.post(url + "/confirm", headers=HEADERS, json={"preview": preview}).json()["state"] == "pending"
    assert library_api.post(url + "/retry", headers=HEADERS).json()["state"] == "unavailable"
    _save(db_uri=uri, page_id=page, text="One edit after the uncertain response")
    assert library_api.post(url + "/retry", headers=HEADERS).json()["state"] == "synced"
    assert len(provider.creates) == 1 and provider.updates == ["One edit after the uncertain response"]


def test_a_page_changed_after_the_approval_asks_again_and_says_why(page_world):
    uri, page, provider = page_world
    _approve(page_world)
    _save(db_uri=uri, page_id=page, text="Changed after the click")
    state = _sync(page_world)
    assert (state.state, state.error, state.destination.ref) == ("needs_consent", "preview_changed", provider.issue)
    assert not provider.creates and not due_pages(db_uri=uri, owner="owner", recover=True)
    # The same person approves the page as it is now, also after someone renamed the ticket.
    provider.renamed = " (renamed)"
    assert _approve(page_world).destination.label.endswith("(renamed)")
    assert _sync(page_world).state == "synced"
    assert list(provider.documents.values()) == ["Changed after the click"]


def test_concurrent_confirmations_create_only_one_document(page_world):
    uri, page, provider = page_world
    args = {"db_uri": uri, "owner": "owner", "page_id": page}
    preview = library_linear.preview(**args, choice=library_linear.TargetChoice(kind="issue", ref=provider.issue))
    with ThreadPoolExecutor(max_workers=2) as executor:
        states = list(executor.map(lambda _: library_linear.confirm(**args, shown=preview), range(2)))
    assert [state.state for state in states] == ["pending", "pending"]
    assert _sync(page_world).state == "synced"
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

    def upload(*, provider, path, media_type, data):
        sent.append((path, media_type, data))
        return asset

    monkeypatch.setattr(sync, "upload_image", upload)
    updated = library_linear.preview(**args, choice=choice)
    assert updated.version == preview.version and updated.image_digest != preview.image_digest
    provider.drop_create = True
    library_linear.confirm(**args, shown=updated)
    assert _sync(page_world).state == "unavailable"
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
    def upload(*, provider, path, media_type, data):
        calls.append(path)
        return "https://uploads.linear.app/fixture/diagram.png"
    monkeypatch.setattr(sync, "upload_image", upload)
    class Worker:
        def page_opened(self, *, owner, page_id):
            sync.reconcile_page(db_uri=uri, owner_user_id=owner, page_id=page_id)

    monkeypatch.setattr(library_api.app.state, "findings_sync_worker", Worker(), raising=False)
    result = library_api.post(url + "/confirm", headers=HEADERS, json={"preview": preview})
    assert result.json()["state"] == "pending"
    assert library_api.get(url, headers=HEADERS).json()["state"] == "synced"
    assert calls == ["images/diagram.png"]
    published = next(iter(provider.documents.values()))
    assert "uploads.linear.app" in published and "unrelated" not in published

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
    library_linear.confirm(**args, shown=shown)
    assert _sync(page_world).state == "synced"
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
    library_linear.confirm(**args, shown=shown)
    linked = _sync(page_world)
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
    library_linear.confirm(**args, shown=shown)
    confirmed = _sync(page_world)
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


ASSET = "https://uploads.linear.app/fixture/"
RESPELLINGS = {
    "link": ("See [the plan](https://example.com/plan).", lambda body: body.replace("(https://example.com/plan)", "(<https://example.com/plan>)")),
    "table": ("| a | b |\n|---|---|\n| 1 | 2 |", lambda body: body.replace("|---|---|", "| -- | -- |")),
    "list": ("Decisions:\n- one\n- two", lambda body: body.replace(":\n- one\n- two", ":\n\n* one\n* two")),
    "line break": ("One line  \nand the next", lambda body: body.replace("line  \n", "line\n")),
    "bare link": ("See https://example.com/a now", lambda body: body.replace(
        "https://example.com/a", "[https://example.com/a](<https://example.com/a>)")),
    "link title": ('[plan](https://example.com/plan "The plan")', lambda body: body.replace(' "The plan"', "")),
}


@pytest.fixture
def uploads(monkeypatch):
    """Each upload gets an address of its own."""
    sent = []

    def upload(*, provider, path, media_type, data):
        sent.append((path, data))
        return f"{ASSET}{len(sent)}"

    monkeypatch.setattr(sync, "upload_image", upload)
    return sent


def _picture(world, home, data):
    uri, page, _ = world
    image = store_pasted_image(db_uri=uri, owner_user_id="owner", page_id=page, data=data)
    (file,) = home.home.rglob(image.path.split("/")[-1])
    return image, file


@pytest.mark.parametrize("respelling", RESPELLINGS)
def test_linears_own_spelling_is_not_a_teammates_edit(page_world, respelling):
    uri, page, provider = page_world
    text, provider.respell = RESPELLINGS[respelling]
    _link(page_world, text=text)
    (doc,) = provider.documents
    assert provider.documents[doc] != text and _body(page_world) == text
    for _ in range(3):
        assert _sync(page_world).state == "synced"
    assert not provider.updates and _body(page_world) == text

    _save(db_uri=uri, page_id=page, text=text + "\n\nMine.")
    assert _sync(page_world).state == "synced"
    assert provider.updates == [text + "\n\nMine."] and _body(page_world) == text + "\n\nMine."

    provider.documents[doc] += "\n\nTheirs."
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == provider.documents[doc]


@pytest.mark.parametrize("respelling", RESPELLINGS)
def test_linears_own_spelling_confirms_an_edit_whose_answer_was_lost(page_world, respelling):
    uri, page, provider = page_world
    text, provider.respell = RESPELLINGS[respelling]
    _link(page_world)
    _save(db_uri=uri, page_id=page, text=text)
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    assert _sync(page_world).state == "synced"
    assert len(provider.updates) == 1 and _body(page_world) == text


@pytest.mark.parametrize(("text", "other"), [
    ("a **b**", "a b"), ("- a", "a"), ("# a", "a"), ("a b", "ab"), ("[a](https://b.example)", "[a](https://c.example)"),
    ("`a`", "a"), ("1. a", "- a"),
])
def test_an_edit_a_reader_can_see_is_not_taken_as_sent(text, other):
    assert not sync._reads_alike(text, other)


def test_an_image_in_its_own_paragraph_reads_like_one_within_a_line():
    assert sync._reads_alike("before ![x](a.png) after", "before\n\n![x](<a.png>)\n\nafter")


def test_an_answer_lost_after_a_teammates_edit_is_no_conflict(page_world):
    text, respell = RESPELLINGS["link"]
    uri, page, provider = page_world
    provider.respell, provider.drop_create = respell, True
    _save(db_uri=uri, page_id=page, text=text)
    _approve(page_world)
    assert _sync(page_world).state == "unavailable"
    (doc,) = provider.documents
    provider.documents[doc] += "\n\nTheirs."
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == provider.documents[doc] and len(provider.creates) == 1

    _save(db_uri=uri, page_id=page, text=_body(page_world) + "\n\n- Mine.")
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    provider.respell = lambda body: body.replace("- Mine", "* Mine")
    provider.documents[doc] = provider.respell(provider.documents[doc])
    assert _sync(page_world).state == "synced"
    assert len(provider.updates) == 1 and _body(page_world).endswith("- Mine.")


def test_a_change_of_marks_or_line_ends_syncs_both_ways(page_world):
    uri, page, provider = page_world
    _link(page_world, text="```diff\n+ added\n```\n\nEnd")
    (doc,) = provider.documents
    _save(db_uri=uri, page_id=page, text="```diff\n- added\n```\n\nEnd")
    assert _sync(page_world).state == "synced"
    assert provider.documents[doc] == "```diff\n- added\n```\n\nEnd"
    provider.documents[doc] = "```diff\n- added\n```\n\nEnd  \nof it"
    _sync(page_world)
    provider.documents[doc] = "```diff\n* added\n```\n\nEnd  \nof it"
    _sync(page_world)
    assert _body(page_world) == provider.documents[doc]


def test_an_unchanged_page_is_not_parsed_and_no_parse_holds_the_writer(page_world, monkeypatch):
    uri, page, provider = page_world
    _link(page_world)
    restore = sync.restore_images
    monkeypatch.setattr(sync, "restore_images", lambda **_: pytest.fail("nothing changed"))
    assert _sync(page_world).state == "synced"
    parsed = []

    def restored(**kwargs):
        with write_transaction(db_uri=uri):
            parsed.append(kwargs["markdown"])
        return restore(**kwargs)

    monkeypatch.setattr(sync, "restore_images", restored)
    provider.documents[next(iter(provider.documents))] = "Theirs"
    assert _sync(page_world).state == "synced"
    assert parsed == ["Theirs"] and _body(page_world) == "Theirs"


def test_a_replaced_image_file_goes_without_a_page_edit(page_world, factory_home, uploads):
    from cowork.factory.findings_sync_worker import image_stamps
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    uri, _, provider = page_world
    image, file = _picture(page_world, factory_home, PNG)
    linked = _link(page_world, text=f"![Chart]({image.link})")
    before = image_stamps(db_uri=uri, owner="owner")
    file.write_bytes(OTHER_PNG)
    assert image_stamps(db_uri=uri, owner="owner") != before
    state = _sync(page_world)
    assert (state.state, state.common_version) == ("synced", linked.common_version)
    assert uploads == [(image.path, PNG), (image.path, OTHER_PNG)]
    assert provider.updates == [f"![Chart](<{ASSET}2>)"]
    # The first picture again: Linear has it already, and still has to show it.
    file.write_bytes(PNG)
    _sync(page_world)
    assert len(uploads) == 2 and provider.updates[-1] == f"![Chart](<{ASSET}1>)"
    _sync(page_world)
    assert len(provider.updates) == 2


def test_the_text_goes_without_a_missing_image_until_the_file_is_back(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    image, file = _picture(page_world, factory_home, PNG)
    file.unlink()
    _link(page_world)
    (doc,) = provider.documents
    text = f"New text.\n\n![Chart]({image.link})"
    _save(db_uri=uri, page_id=page, text=text)
    state = _sync(page_world)
    assert (state.state, state.error, state.error_image) == ("unavailable", "image_unavailable", image.path)
    name = image.path.split("/")[-1]
    assert provider.documents[doc] == f"New text.\n\n`{name}`"
    # A retry with the file still away changes nothing in Linear.
    assert _sync(page_world).error == "image_unavailable" and len(provider.updates) == 1
    provider.documents[doc] += "\n\nTheirs."
    assert _sync(page_world).error == "image_unavailable"
    assert _body(page_world) == text + "\n\nTheirs."
    file.write_bytes(PNG)
    state = _sync(page_world)
    assert (state.state, state.error, state.error_image) == ("synced", None, None)
    assert provider.documents[doc] == f"New text.\n\n![Chart](<{ASSET}1>)\n\nTheirs."


def test_one_failed_upload_leaves_the_text_and_goes_on_a_retry(page_world, factory_home, uploads, monkeypatch):
    from cowork.factory.library_linear_markdown import ImageRefusal
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    image, _ = _picture(page_world, factory_home, PNG)
    _link(page_world)
    upload = sync.upload_image

    def refuse(*, path, **_):
        raise ImageRefusal("image_upload_failed", image=path)

    monkeypatch.setattr(sync, "upload_image", refuse)
    _save(db_uri=uri, page_id=page, text=f"New text ![Chart]({image.link})")
    for _ in range(2):
        state = _sync(page_world)
        assert (state.error, state.error_image) == ("image_upload_failed", image.path)
    assert len(provider.updates) == 1 and provider.updates[0].startswith("New text `")
    monkeypatch.setattr(sync, "upload_image", upload)
    assert _sync(page_world).state == "synced"
    assert provider.updates[-1] == f"New text ![Chart](<{ASSET}1>)"


def test_a_conflict_stays_in_the_state_when_the_project_loses_its_connection(page_world, factory_work_item_project):
    uri, page, provider = page_world
    _link(page_world)
    (doc,) = provider.documents
    _save(db_uri=uri, page_id=page, text="Mine")
    provider.documents[doc] = "Theirs"
    conflict = _sync(page_world)
    assert conflict.state == "conflict"
    with write_transaction(db_uri=uri) as db:
        db.get(Project, UUID(factory_work_item_project)).code_connections = []
    broken = library_linear.status(**_args(page_world))
    assert (broken.state, broken.error) == ("unavailable", "linear_connection_missing")
    kept = {"conflict_version", "common_version", "last_synced_at", "document_url", "destination"}
    assert broken.model_dump(include=kept) == conflict.model_dump(include=kept)


def test_a_cleared_page_that_never_went_keeps_the_images_of_a_teammates_edit(page_world):
    uri, page, provider = page_world
    text = "Some text\n\n![x](https://o.example/a.png)\n\nEnd"
    _link(page_world, text=text)
    (doc,) = provider.documents
    _save(db_uri=uri, page_id=page, text="")
    assert _sync(page_world).error == "empty_document"
    assert not provider.updates
    provider.documents[doc] = provider.documents[doc].replace("End", "End, theirs")
    assert _resolve(page_world, _sync(page_world), "discard").state == "synced"
    assert _body(page_world) == text.replace("End", "End, theirs")


def test_text_typed_while_an_emptied_page_syncs_is_not_refused_as_empty(page_world, monkeypatch):
    uri, page, provider = page_world
    _link(page_world)
    _save(db_uri=uri, page_id=page, text="")
    read, reads = provider.read_document, []

    def typed(**document):
        reads.append(document)
        if len(reads) == 2:
            # The sync has chosen the empty version, and reads Linear once more before it sends.
            _save(db_uri=uri, page_id=page, text="Typed again")
        return read(**document)

    monkeypatch.setattr(provider, "read_document", typed)
    assert (state := _sync(page_world)).state == "pending" and state.error is None
    assert _sync(page_world).state == "synced"
    assert list(provider.documents.values()) == ["Typed again"]


def test_an_image_that_stays_missing_is_logged_once(page_world, factory_home, uploads, caplog):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    image, file = _picture(page_world, factory_home, PNG)
    _link(page_world)
    file.unlink()
    _save(db_uri=uri, page_id=page, text=f"New text ![Chart]({image.link})")
    for _ in range(3):
        assert _sync(page_world).error == "image_unavailable"
    assert len([r for r in caplog.records if getattr(r, "event", None) == "factory_linear_sync_failed"]) == 1


def test_a_failed_sync_logs_its_cause_once_and_none_of_linears_text(page_world, monkeypatch, caplog):
    import httpx

    uri, page, provider = page_world
    _link(page_world)

    def read(**_):
        try:
            raise httpx.ReadTimeout("no answer about Starting notes")
        except httpx.ReadTimeout:
            raise LinearRefusal("linear_failed: no answer about Starting notes") from None

    monkeypatch.setattr(provider, "read_document", read)
    for _ in range(2):
        assert _sync(page_world).error == "linear_failed"
    (record,) = [r for r in caplog.records if getattr(r, "event", None) == "factory_linear_sync_failed"]
    assert (record.page_id, record.reason, record.error_class) == (page, "linear_failed", "ReadTimeout")
    assert "Starting notes" not in str(record.__dict__)


def test_an_external_image_survives_every_edit_in_linear(page_world):
    provider = page_world[2]
    text = "Intro\n\n![](https://o.example/a.png)\n\n![b](https://o.example/b.png) ![b](https://o.example/c.png)"
    _link(page_world, text=text)
    (doc,) = provider.documents
    assert "![" not in provider.documents[doc]
    provider.documents[doc] = provider.documents[doc].replace("Intro", "Theirs")
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == text.replace("Intro", "Theirs")


def test_an_image_that_cannot_be_placed_is_offered_back(page_world):
    provider = page_world[2]
    text = "![plan](https://o.example/a.png)\n\n[plan](https://o.example/a.png)"
    _link(page_world, text=text)
    (doc,) = provider.documents
    provider.documents[doc] = "[plan](<https://o.example/a.png>)\n\nTheirs."
    state = _sync(page_world)
    assert state.state == "conflict" and _body(page_world) == provider.documents[doc]
    # Nobody edited the page here, so the reader asks about the images and not about "your change".
    assert state.conflict_images
    # Their edits stay in both answers. Only the link's reading differs.
    provider.documents[doc] += " And more."
    state = _sync(page_world)
    assert _resolve(page_world, state, "apply").state == "synced"
    assert _body(page_world) == "![plan](https://o.example/a.png)\n\nTheirs. And more."


def test_an_edit_made_during_an_image_conflict_is_the_persons_own(page_world):
    uri, page, provider = page_world
    _link(page_world, text="![plan](https://o.example/a.png)\n\n[plan](https://o.example/a.png)")
    (doc,) = provider.documents
    provider.documents[doc] = "[plan](<https://o.example/a.png>)\n\nTheirs."
    assert _sync(page_world).conflict_images
    _save(db_uri=uri, page_id=page, text=_body(page_world) + "\n\nMine.")
    state = _sync(page_world)
    assert state.state == "conflict" and not state.conflict_images
    assert _resolve(page_world, state, "apply").state == "synced"
    assert "Mine." in provider.documents[doc] and "Theirs." in provider.documents[doc]


def test_a_second_edit_during_a_conflict_never_shares_a_local_file(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    private, _ = _picture(page_world, factory_home, PNG)
    _link(page_world, text="Intro\n\n```\nsample\n```\n\nEnd\n")
    (doc,) = provider.documents
    # They write the path inside the code block while the person takes the block's fences away.
    provider.documents[doc] = provider.documents[doc].replace("sample\n", f"sample\n![b]({private.link})\n")
    _save(db_uri=uri, page_id=page, text="Intro\n\nsample\n\nEnd\n")
    assert _sync(page_world).state == "conflict"
    _save(db_uri=uri, page_id=page, text="Intro\n\nsample\n\nEnd\n\nMore\n")
    state = _sync(page_world)
    assert _resolve(page_world, state, "apply").state == "synced"
    assert "More" in provider.documents[doc] and private.link not in _body(page_world) and not uploads


def test_a_stopped_page_can_move_and_come_back(page_world):
    uri, page, provider = page_world
    _link(page_world, text="Common")
    (first,) = provider.documents
    with pytest.raises(LinearRefusal, match="already_linked"):
        _approve(page_world, kind="project")
    stopped = library_linear.stop(**_args(page_world))
    assert (stopped.state, stopped.destination.ref) == ("stopped", provider.issue)
    assert stopped.document_url.endswith(first) and stopped.last_synced_at is not None
    assert library_linear.status(**_args(page_world)) == stopped
    _save(db_uri=uri, page_id=page, text="Common\n\nMine.")
    assert not due_pages(db_uri=uri, owner="owner", recover=True)
    _link(page_world, kind="project")
    assert [ref for ref, _ in provider.creates] == [provider.issue, provider.project]
    assert provider.documents[first] == "Common"

    # Back to the ticket: its document is still there, so edits made on both sides since then meet.
    library_linear.stop(**_args(page_world))
    provider.documents[first] = "Theirs.\n\nCommon"
    _approve(page_world)
    state = _sync(page_world)
    assert state.state == "conflict" and len(provider.creates) == 2
    assert _resolve(page_world, state, "apply").state == "synced"
    assert provider.documents[first] == _body(page_world) == "Theirs.\n\nCommon\n\nMine."


def test_a_page_stopped_before_anything_was_reserved_is_local(page_world):
    _approve(page_world)
    assert library_linear.stop(**_args(page_world)).state == "local"
    assert _shown(page_world) is None


def test_a_stop_while_linear_creates_the_document_keeps_it_for_the_next_approval(page_world):
    provider = page_world[2]
    create = provider.create_document

    def stopped(**document):
        library_linear.stop(**_args(page_world))
        return create(**document)

    provider.create_document = stopped
    _approve(page_world)
    state = _sync(page_world)
    assert (state.state, state.destination.ref, state.document_url) == ("stopped", provider.issue, None)
    assert _shown(page_world).state == "stopped"
    (doc,) = provider.documents
    _approve(page_world)
    state = _sync(page_world)
    assert state.state == "synced" and state.document_url.endswith(doc)
    assert len(provider.creates) == 1


def test_a_stop_after_two_unanswered_approvals_still_names_the_ticket(page_world):
    """Linear can still show the document that no request got an answer about."""
    provider = page_world[2]

    def unanswered(**_):
        raise LinearRefusal("unavailable")

    provider.create_document = unanswered
    _approve(page_world)
    _sync(page_world)
    library_linear.stop(**_args(page_world))
    _approve(page_world)
    state = library_linear.stop(**_args(page_world))
    assert (state.state, state.destination.ref) == ("stopped", provider.issue)
    assert _shown(page_world).state == "stopped"


def test_a_stopped_page_without_its_approval_record_can_sync_again(page_world):
    """A rollback of the upload's migration and a new upgrade leave such a row."""
    provider = page_world[2]
    create = provider.create_document

    def stopped(**document):
        library_linear.stop(**_args(page_world))
        return create(**document)

    provider.create_document = stopped
    _approve(page_world)
    _sync(page_world)
    provider.create_document = create
    with write_transaction(db_uri=page_world[0]) as db:
        row = db.get(FindingsSyncRow, (page_world[1], provider.issue))
        row.first_upload = None
        db.add(row)
    assert _shown(page_world).state == "stopped"
    _approve(page_world)
    assert _sync(page_world).state == "synced"
    assert len(provider.creates) == 1


def test_a_stopped_page_names_the_destination_approved_last(page_world):
    provider = page_world[2]
    first = _link(page_world)
    library_linear.stop(**_args(page_world))
    second = _link(page_world, kind="project")
    assert library_linear.stop(**_args(page_world)).document_url == second.document_url
    # The ticket synced before the project did. Its new approval ends before a pass, so only the approval is later.
    _approve(page_world)
    stopped = library_linear.stop(**_args(page_world))
    assert (stopped.destination.ref, stopped.document_url) == (provider.issue, first.document_url)
    assert stopped.last_synced_at < second.last_synced_at
    assert library_linear.status(**_args(page_world)) == stopped
    assert _shown(page_world).last_synced_at == stopped.last_synced_at


@pytest.mark.parametrize(("old", "last"), [
    (["issue"], "project"),
    (["issue", "project"], "issue"),
    (["project"], "issue"),
])
def test_an_approval_stored_without_its_time_counts_as_the_oldest(page_world, old, last):
    from datetime import UTC, datetime, timedelta

    provider = page_world[2]
    for kind in ("issue", "project"):
        _link(page_world, kind=kind)
        library_linear.stop(**_args(page_world))
    with write_transaction(db_uri=page_world[0]) as db:
        for kind in old:
            row = db.get(FindingsSyncRow, (page_world[1], getattr(provider, kind)))
            row.first_upload = {key: value for key, value in row.first_upload.items() if key != "approved_at"}
            # The ticket synced last, and the project's first sync has no answer yet.
            row.last_synced_at = datetime.now(UTC) + timedelta(days=1) if kind == "issue" else None
    assert library_linear.status(**_args(page_world)).destination.ref == getattr(provider, last)
    _shown(page_world)


def test_a_refused_approval_comes_before_a_stopped_sync(page_world):
    uri, page, provider = page_world
    linked = _link(page_world)
    library_linear.stop(**_args(page_world))
    _approve(page_world, kind="project")
    _save(db_uri=uri, page_id=page, text="Changed after the click")
    state = _sync(page_world)
    assert (state.state, state.error, state.destination.ref) == ("needs_consent", "preview_changed", provider.project)
    assert _shown(page_world).error == "preview_changed"
    # Ending the refused approval leaves the older sync, which did reach Linear.
    assert library_linear.stop(**_args(page_world)).document_url == linked.document_url


def test_a_findings_documents_old_row_says_nothing_about_an_ordinary_page(page_world):
    uri, page, provider = page_world
    with write_transaction(db_uri=uri) as db:
        db.add(FindingsSyncRow(page_id=page, issue_id=provider.issue, document_id=str(uuid4()),
                               destination={"ticket": "ENG-1"}, document_url="https://linear.app/example/doc/findings"))
    assert library_linear.status(**_args(page_world)).state == "local" and _shown(page_world) is None


def _pending(world, home):
    _approve(world)


def _synced(world, home):
    _link(world)


def _stopped(world, home):
    _link(world)
    library_linear.stop(**_args(world))


def _refused(world, home):
    _approve(world)
    _save(db_uri=world[0], page_id=world[1], text="Changed after the click")
    _sync(world)


def _conflicting(world, home):
    _link(world, text="Common")
    (doc,) = world[2].documents
    world[2].documents[doc] = "Theirs"
    _save(db_uri=world[0], page_id=world[1], text="Mine")
    _sync(world)


def _missing_image(world, home):
    from tests.factory.test_library_pasted_images import PNG

    image, file = _picture(world, home, PNG)
    _link(world, text=f"![Chart]({image.link})")
    file.unlink()
    _save(db_uri=world[0], page_id=world[1], text=f"New ![Chart]({image.link})")
    _sync(world)


@pytest.mark.usefixtures("handoff_held", "uploads")
@pytest.mark.parametrize(("reach", "state", "error"), [
    (_pending, "pending", None), (_synced, "synced", None), (_stopped, "stopped", None),
    (_refused, "needs_consent", "preview_changed"), (_conflicting, "conflict", None),
    (_missing_image, "unavailable", "image_unavailable"),
])
def test_the_list_shows_each_state_without_a_provider_or_a_connection(
    page_world, factory_home, library_api, monkeypatch, reach, state, error,
):
    from cowork.factory import linear_writes
    from cowork.factory.schemas import factory_api_markers

    uri, page, _ = page_world

    def row():
        rows = library_api.get("/api/v1/factory/library/pages").json()["pages"]
        return next(row for row in rows if row["page_id"] == page)

    # The list route leaves out a field nobody set, so a page never linked has to say null.
    assert row()["linear_sync"] is None
    reach(page_world, factory_home)
    shown = _shown(page_world)
    assert (shown.state, shown.error) == (state, error)
    assert (shown.error_image is not None) == (state == "unavailable")
    assert (shown.last_synced_at is not None) == (state in ("synced", "stopped", "conflict", "unavailable"))

    def opened(*args, **kwargs):
        raise AssertionError("the list opened a connection")

    for module, name in ((sync, "linear_connection"), (linear_writes, "linear_connection"),
                         (sync, "LibraryDocumentProvider"), (sync, "DocumentProvider"), (sync, "check_target")):
        monkeypatch.setattr(module, name, opened)
    assert row()["linear_sync"] == shown.model_dump(mode="json")
    assert set(row()["linear_sync"]) == {"state", "last_synced_at", "error", "error_image"}
    library.trash_page(db_uri=uri, owner_user_id="owner", page_id=page)
    archived, = library.list_pages(db_uri=uri, owner_user_id="owner", include_trashed=True)
    assert archived.trashed_at is not None and archived.linear_sync is None
    assert "library-linear-sync-state" in factory_api_markers()


def test_a_folder_level_shows_the_sync_as_the_list_does(page_world, factory_work_item_project, tmp_path):
    from cowork.factory.library_folder import list_project_library_folder
    from cowork.factory.library_folder_tree import read_folder_level
    from tests.factory.conftest import _set_folder

    uri, _, provider = page_world
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "report.md").write_text("# Report\n")
    _set_folder(db_uri=uri, project_id=factory_work_item_project, folder=notes)
    list_project_library_folder(db_uri=uri, project_id=UUID(factory_work_item_project), owner_user_id="owner")

    def level():
        page, = read_folder_level(db_uri=uri, owner_user_id="owner", project_id=factory_work_item_project, level="",
                                  limit=10, after=None).pages
        return page

    assert level().linear_sync is None
    world = uri, level().page_id, provider
    _link(world)
    assert level().linear_sync == _shown(world) and level().linear_sync.state == "synced"
    library_linear.stop(**_args(world))
    assert level().linear_sync == _shown(world) and level().linear_sync.state == "stopped"


def test_a_list_of_many_pages_names_few_pages_in_each_query(page_world, factory_work_item_project):
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import event

    uri = page_world[0]
    with write_transaction(db_uri=uri) as db:
        pages = []
        for index in range(1_100):
            page = library._new_page(
                owner_user_id="owner", project_id=factory_work_item_project, work_item_id=None, title=f"Note {index}",
                kind="source", at=datetime.now(UTC) - timedelta(minutes=index), path=f"{index}.md", file_origin="folder",
                names=NameFolding(),
            )
            page.head_version = 1
            pages.append(page)
        db.add_all(pages)
        db.flush()
        linked = {pages[index].page_id for index in (0, 600, 1_099)}
        db.add_all(FindingsSyncRow(page_id=page_id, issue_id="issue", document_id=str(uuid4()), enabled=True,
                                   destination={"kind": "issue"}, common_version=1) for page_id in linked)
    named = []

    def record(connection, cursor, statement, parameters, context, executemany):
        if "factory_findings_sync" in statement:
            named.append(len(parameters))

    readers = _engines_for(db_uri=uri).readers
    event.listen(readers, "before_cursor_execute", record)
    try:
        items = library.list_pages(db_uri=uri, owner_user_id="owner")
    finally:
        event.remove(readers, "before_cursor_execute", record)
    assert named == [500, 500, 101]
    assert {item.page_id for item in items if item.linear_sync is not None} == linked
    assert {item.linear_sync.state for item in items if item.linear_sync is not None} == {"synced"}


@pytest.fixture
def published(page_world, monkeypatch):
    """The sync an open list reads at the moment of each event, which finds only what is committed."""
    uri, page, _ = page_world
    shown = []

    def publish():
        item, = (item for item in library.list_pages(db_uri=uri, owner_user_id="owner") if item.page_id == page)
        shown.append(item.linear_sync)

    monkeypatch.setattr(sync.notifier_for(db_uri=uri), "publish_state_change", publish)

    def take():
        taken = [linked and (linked.state, linked.error) for linked in shown]
        shown.clear()
        return taken

    return take


def test_each_change_of_the_sync_wakes_the_list_once_it_is_committed(page_world, factory_work_item_project, published):
    uri, page, provider = page_world
    _approve(page_world)
    assert published() == [("pending", None)]
    # The page is already approved for this ticket, so nothing changes.
    _approve(page_world)
    assert published() == []
    _sync(page_world)
    assert published() == [("synced", None)]
    _sync(page_world)
    assert published() == []

    with write_transaction(db_uri=uri) as db:
        db.get(Project, UUID(factory_work_item_project)).code_connections = []
    _sync(page_world)
    (failure,) = published()
    assert failure[0] == "unavailable"
    _sync(page_world)
    assert published() == []

    library_linear.stop(**_args(page_world))
    assert published() == [("stopped", None)]
    library_linear.stop(**_args(page_world))
    assert published() == []


@pytest.mark.parametrize("action", ["apply", "discard"])
def test_settling_a_conflict_wakes_the_list(page_world, factory_home, published, action):
    _conflicting(page_world, factory_home)
    assert published()[-1] == ("conflict", None)
    _resolve(page_world, library_linear.status(**_args(page_world)), action)
    # An applied edit still has to reach Linear when the conflict ends.
    assert published() == ([("pending", None), ("synced", None)] if action == "apply" else [("synced", None)])


def test_a_list_read_during_a_pass_never_calls_a_failing_page_synced(page_world, published):
    uri, page, provider = page_world
    _link(page_world)
    _save(db_uri=uri, page_id=page, text="![x](http://o.example/a.png)")
    assert _sync(page_world).error == "unsupported_image"
    read, seen = provider.read_document, []

    def reading(**document):
        seen.append(_shown(page_world).state)
        return read(**document)

    provider.read_document = reading
    published()
    _sync(page_world)
    assert len(seen) > 1 and set(seen) == {"unavailable"}
    assert published() == []
    _save(db_uri=uri, page_id=page, text="No image")
    assert _sync(page_world).state == "synced"
    assert published()[-1] == ("synced", None)


def test_a_replaced_image_wakes_a_list_that_read_it_as_pending(page_world, factory_home, uploads, published):
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    provider = page_world[2]
    image, file = _picture(page_world, factory_home, PNG)
    _link(page_world, text=f"![Chart]({image.link})")
    published()
    update, seen = provider.update_document, []

    def updating(**document):
        seen.append(_shown(page_world).state)
        return update(**document)

    provider.update_document = updating
    file.write_bytes(OTHER_PNG)
    _sync(page_world)
    assert seen == ["pending"]
    assert published() == [("synced", None)]
    _sync(page_world)
    assert published() == []


def test_a_second_missing_image_wakes_the_list_and_the_same_one_does_not(page_world, factory_home, uploads, published):
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    uri, page, _ = page_world
    first, first_file = _picture(page_world, factory_home, PNG)
    second, second_file = _picture(page_world, factory_home, OTHER_PNG)
    _link(page_world)
    for file in (first_file, second_file):
        file.unlink()
    _save(db_uri=uri, page_id=page, text=f"![One]({first.link})\n\n![Two]({second.link})")
    _sync(page_world)
    assert _shown(page_world).error_image == first.path
    published()
    _sync(page_world)
    assert published() == []
    first_file.write_bytes(PNG)
    _sync(page_world)
    assert published() == [("unavailable", "image_unavailable")]
    assert _shown(page_world).error_image == second.path


def test_a_failure_counts_as_new_when_it_names_another_image(page_world):
    from cowork.factory.library_linear_markdown import ImageRefusal

    target = _link(page_world).destination

    def failed(image):
        return sync._remember_error(page_world[0], target, ImageRefusal("image_unavailable", image=image), earlier=None)

    assert [failed("one.png"), failed("one.png"), failed("two.png")] == [True, False, True]


def test_an_approval_keeps_its_time_after_the_page_lands(page_world):
    from cowork.factory.library_linear_contracts import ApprovedUpload

    provider = page_world[2]
    _approve(page_world)
    approved = _row(page_world, ref=provider.issue).first_upload
    assert _sync(page_world).state == "synced"
    assert _row(page_world, ref=provider.issue).first_upload == approved
    assert ApprovedUpload.model_validate(approved).approved_at.utcoffset() is not None


def test_a_deleted_document_is_replaced_after_a_stop(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    provider = page_world[2]
    image, _ = _picture(page_world, factory_home, PNG)
    _link(page_world, text=f"![Chart]({image.link})")
    (first,) = provider.documents
    provider.trashed.add(first)
    state = _sync(page_world)
    assert (state.state, state.error) == ("unavailable", "document_unavailable")
    library_linear.stop(**_args(page_world))
    _approve(page_world)
    assert _sync(page_world).state == "synced"
    assert len(provider.creates) == 2 and len(uploads) == 2
    assert provider.documents[next(doc for doc in provider.documents if doc != first)] == f"![Chart](<{ASSET}2>)"


def test_a_stop_during_an_upload_ends_it_before_the_document(page_world, factory_home, monkeypatch):
    from tests.factory.test_library_pasted_images import PNG

    provider = page_world[2]
    image, _ = _picture(page_world, factory_home, PNG)
    _save(db_uri=page_world[0], page_id=page_world[1], text=f"![Chart]({image.link})")

    def stopped(**_):
        library_linear.stop(**_args(page_world))
        return ASSET + "1"

    monkeypatch.setattr(sync, "upload_image", stopped)
    _approve(page_world)
    assert _sync(page_world).state == "local"
    assert not provider.creates


def test_a_renamed_ticket_shows_its_new_name(page_world):
    provider = page_world[2]
    _link(page_world)
    provider.renamed = " (renamed)"
    state = _sync(page_world)
    assert state.state == "synced" and state.destination.label.endswith("(renamed)")


def test_an_image_pasted_in_linear_becomes_a_library_image(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    _link(page_world, text="Notes")
    (doc,) = provider.documents
    provider.pasted = {ASSET + "board": PNG, ASSET + "clip": b"not an image"}
    provider.documents[doc] = f"Notes\n\n![Board](<{ASSET}board>)\n\n![Clip](<{ASSET}clip>)"
    assert _sync(page_world).state == "synced"
    body = _body(page_world)
    path = body[body.index("](<") + 3:body.index(">)")]
    (file,) = factory_home.home.rglob(path.split("/")[-1])
    assert path.startswith("../images/") and file.read_bytes() == PNG
    assert body.endswith(f"![Clip](<{ASSET}clip>)")
    _save(db_uri=uri, page_id=page, text=body + "\n\nMine.")
    assert _sync(page_world).state == "synced"
    assert provider.documents[doc] == f"Notes\n\n![Board](<{ASSET}board>)\n\n![Clip](<{ASSET}clip>)\n\nMine."
    assert not uploads


def test_a_file_moved_on_disk_is_not_written_again(page_world, factory_home):
    uri, page, provider = page_world
    _link(page_world)
    detail = library.get_page(db_uri=uri, owner_user_id="owner", page_id=page)
    (file,) = factory_home.home.rglob(detail.path.split("/")[-1])
    file.rename(file.with_name("moved.md"))
    provider.documents[next(iter(provider.documents))] = "Theirs"
    state = _sync(page_world)
    assert (state.state, state.error) == ("unavailable", "page_file_missing")
    assert not file.exists()


def test_a_path_from_linear_inside_code_never_becomes_a_live_image(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    image, _ = _picture(page_world, factory_home, PNG)
    _link(page_world, text="```\nsample\n```\n\nEnd")
    (doc,) = provider.documents
    provider.documents[doc] = f"```\nsample\n![x]({image.link})\n```\n\nEnd"
    _save(db_uri=uri, page_id=page, text="sample\n\nEnd")
    state = _sync(page_world)
    assert state.state == "conflict"
    _resolve(page_world, state, "apply")
    assert not uploads and image.link not in _body(page_world)


def test_applying_an_edit_keeps_an_image_named_by_a_label(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    image, _ = _picture(page_world, factory_home, PNG)
    text = f"First ![Chart][c] line\n\nMiddle\n\n[c]: {image.link}"
    _link(page_world, text=text)
    (doc,) = provider.documents
    provider.documents[doc] = provider.documents[doc].replace("Middle", "Theirs")
    _save(db_uri=uri, page_id=page, text=text.replace("First", "Mine"))
    state = _sync(page_world)
    assert state.state == "conflict"
    assert _resolve(page_world, state, "apply").state == "synced"
    assert provider.documents[doc].startswith(f"Mine ![Chart](<{ASSET}1>) line\n\nTheirs")
    assert len(uploads) == 1


@pytest.mark.usefixtures("handoff_held")
def test_a_refusal_says_what_to_fix(page_world, library_api, factory_home):
    uri, page, provider = page_world
    url = f"/api/v1/factory/library/pages/{page}/linear-sync"
    choice = {"kind": "issue", "ref": provider.issue}
    for link, code, named in (("../images/gone.png", "image_unavailable", "images/gone.png"),
                              ("http://o.example/a.png", "unsupported_image", "http://o.example/a.png")):
        _save(db_uri=uri, page_id=page, text=f"![x]({link})")
        refused = library_api.post(url + "/preview", headers=HEADERS, json=choice)
        assert (refused.status_code, refused.json()["detail"]) == (409, {"error": code, "image": named})
    _save(db_uri=uri, page_id=page, text="Text <!-- a note to self -->")
    assert library_api.post(url + "/preview", headers=HEADERS, json=choice).json()["hidden_comments"] == 1
    with write_transaction(db_uri=uri) as db:
        db.delete(db.get(FactoryProjectLinearTeam, UUID(library.get_page(db_uri=uri, owner_user_id="owner", page_id=page).project_id)))
    assert library_api.post(url + "/preview", headers=HEADERS, json=choice).json()["detail"] == "team_missing"


async def test_a_slow_or_failing_page_holds_no_other_page_back(page_world, monkeypatch):
    import asyncio
    import threading

    from cowork.factory import findings_sync_worker as workers

    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    monkeypatch.setattr(workers, "SCAN_SECONDS", 0.02)
    monkeypatch.setattr(workers, "due_pages", lambda **_: {"slow": None, "broken": None, "last": None})
    release, synced = threading.Event(), asyncio.Event()
    calls = []
    worker = workers.FindingsSyncWorker(db_uri=page_world[0])

    def reconcile(*, page_id, **_):
        calls.append(page_id)
        if page_id == "slow":
            release.wait(5)
        elif page_id == "broken":
            raise OSError("disk")
        else:
            worker.loop.call_soon_threadsafe(synced.set)

    monkeypatch.setattr(workers, "reconcile_page", reconcile)
    task = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(synced.wait(), 3)
        await asyncio.sleep(0.1)
        assert calls.count("slow") == 1
    finally:
        release.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_the_worker_sends_an_image_replaced_while_nobody_reads_the_page(page_world, factory_home, uploads, monkeypatch):
    import asyncio

    from cowork.factory import findings_sync_worker as workers
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    provider = page_world[2]
    image, file = _picture(page_world, factory_home, PNG)
    _link(page_world, text=f"![Chart]({image.link})")
    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    monkeypatch.setattr(workers, "SCAN_SECONDS", 0.02)
    worker = workers.FindingsSyncWorker(db_uri=page_world[0])
    task = asyncio.create_task(worker.run())

    async def until(done):
        while not done():
            await asyncio.sleep(0.02)
    try:
        await asyncio.wait_for(until(lambda: worker.stamps and not worker.syncing), 5)
        file.write_bytes(OTHER_PNG)
        await asyncio.wait_for(until(lambda: provider.updates), 5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert uploads[-1] == (image.path, OTHER_PNG)


def test_the_upload_rollback_keeps_the_link_and_drops_only_its_own_columns(page_world, factory_home):
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory import lineage
    from cowork.factory.connection_rules import migration_engine

    _link(page_world)
    added = {"first_upload", "image_receipts", "sent_images", "error_image"}
    engine = migration_engine(db_uri=factory_home.db_uri)

    def columns(connection):
        schema = inspect(connection)
        return {(table, column["name"]) for table in schema.get_table_names() for column in schema.get_columns(table)}

    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            at_the_heads = columns(connection)
            # Below the work items' title_from, which a later revision added.
            command.downgrade(config, "348ce4e0906f")
            before = columns(connection)
            # From the upload's last revision, so what a later one adds doesn't count.
            command.downgrade(config, "e27d90b4c6f1")
            with_upload = columns(connection)
            command.downgrade(config, "b3ad5f1726d4@14b7cf30182e")
            assert with_upload - columns(connection) == {("factory_findings_sync", name) for name in added}
            # The earlier sidecar can't read a page's destination, so the link is kept but no longer runs.
            assert connection.exec_driver_sql("SELECT page_id, enabled FROM factory_findings_sync").fetchall() == [
                (page_world[1], 0)]
            command.upgrade(config, "heads")
            assert columns(connection) == at_the_heads
    finally:
        engine.dispose()


@pytest.mark.parametrize("landed", [True, False])
def test_a_lost_answer_with_a_missing_image_never_stops_the_page(page_world, factory_home, uploads, landed):
    from tests.factory.test_library_pasted_images import PNG

    uri, page, provider = page_world
    image, file = _picture(page_world, factory_home, PNG)
    _link(page_world)
    (doc,) = provider.documents
    before = provider.documents[doc]
    file.unlink()
    _save(db_uri=uri, page_id=page, text=f"New.\n\n![Chart]({image.link})")
    provider.drop_update = True
    assert _sync(page_world).error == "unavailable"
    if not landed:
        provider.documents[doc] = before
    assert _sync(page_world).error == "image_unavailable"
    file.write_bytes(PNG)
    assert _sync(page_world).state == "synced"
    assert provider.documents[doc] == f"New.\n\n![Chart](<{ASSET}1>)"


SPELLED = [
    ("Plan\n\n- one\n- two\n- three\n- four\n", ("- ", "* ")),
    ("[one](https://o.example/1)\n[two](https://o.example/2)\n[three](https://o.example/3)\n[four](https://o.example/4)\n",
     (r"\((https://[^)]*)\)", r"(<\1>)")),
    ("| h |\n|---|\n| one |\n| two |\n| three |\n| four |\n", (r"\|---\|", "| -- |")),
    ("| h |\n| - |\n| one       |\n| two       |\n| three     |\n| four      |\n", (r" +\|", " |")),
]


@pytest.mark.parametrize(("text", "spelling"), SPELLED, ids=["list", "links", "table", "padded table"])
@pytest.mark.parametrize("ends", ["\n", ""])
def test_a_merge_keeps_both_edits_through_linears_spelling(page_world, text, spelling, ends):
    import re

    uri, page, provider = page_world
    provider.respell = lambda body: re.sub(*spelling, body).rstrip("\n") + ends
    _link(page_world, text=text)
    (doc,) = provider.documents
    provider.documents[doc] = provider.documents[doc].replace("four", "four, theirs")
    _save(db_uri=uri, page_id=page, text=text.replace("one", "one, mine"))
    state = _sync(page_world)
    assert state.state == "conflict"
    _save(db_uri=uri, page_id=page, text=_body(page_world).replace("two", "two, mine too"))
    state = _sync(page_world)
    assert _resolve(page_world, state, "apply").state == "synced"
    for words in ("one, mine", "two, mine too", "four, theirs"):
        assert words in provider.documents[doc] and words in _body(page_world)


@pytest.mark.parametrize("mine", ["- mine", "plain"])
@pytest.mark.parametrize("ends", ["\n", ""])
@pytest.mark.parametrize("own_end", ["\n", ""])
def test_a_teammates_words_after_a_lost_answer_are_never_dropped(page_world, mine, ends, own_end):
    uri, page, provider = page_world
    provider.respell = lambda body: body.replace("- ", "* ").rstrip("\n") + ends
    _link(page_world, text="Intro" + own_end)
    (doc,) = provider.documents
    _save(db_uri=uri, page_id=page, text=f"Intro\n\n{mine}{own_end}")
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    provider.documents[doc] = provider.documents[doc].rstrip("\n") + "\n\nTheirs." + ends
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == provider.documents[doc] and len(provider.updates) == 1


def _linear_lists(body):
    """Linear writes each list level with two spaces and a star, and drops the final newline."""
    import re

    return re.sub(r"(?m)^([ \t]*)- ", lambda item: "  " * (len(item[1].expandtabs(4)) // 4) + "* ", body).rstrip("\n")


LIST = "- one\n    - a\n    - b\n- two\n- three\n\nEnd\n"


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize(("mine", "merged"), [
    (LIST.replace("- two", "    - two"), "* one\n  * a\n  * b\n  * two\n* three"),
    (LIST.replace("    - b", "- b"), "* one\n  * a\n* b\n* two\n* three"),
    (LIST.replace("- b", "- b, mine"), "* one\n  * a\n  * b, mine\n* two\n* three"),
    (LIST.replace("- b", "- b\n    - c"), "* one\n  * a\n  * b\n  * c\n* two\n* three"),
    (LIST.replace("- b", "- b\n        - c"), "* one\n  * a\n  * b\n    * c\n* two\n* three"),
], ids=["nested", "un-nested", "edited", "added", "one level deeper"])
def test_a_list_keeps_its_levels_through_a_merge(page_world, mine, merged, answered):
    uri, page, provider = page_world
    provider.respell = _linear_lists
    _link(page_world, text=LIST)
    (doc,) = provider.documents
    before = provider.documents[doc]
    _save(db_uri=uri, page_id=page, text=mine)
    if not answered:
        provider.drop_update = True
        assert _sync(page_world).state == "unavailable"
    provider.documents[doc] = before.replace("End", "End, theirs")
    state = _sync(page_world)
    assert state.state == "conflict"
    assert _resolve(page_world, state, "apply").state == "synced"
    assert _body(page_world) == provider.documents[doc] == merged + "\n\nEnd, theirs"


def test_a_tab_makes_one_list_level():
    base = "- one\n\t- a\n\t- b\n"
    assert sync._apply_local_edits(base, base.replace("- b", "- b, mine"), "* one\n  * a\n  * b\n") == "* one\n  * a\n  * b, mine\n"


def test_code_in_a_list_item_moves_with_the_item():
    base = "- one\n    - a\n\n      ```\n      x\n        y\n      ```\n- two\n"
    remote = "* one\n  * a\n\n    ```\n    x\n      y\n    ```\n* two\n"
    assert sync._apply_local_edits(base, base.replace("  y", "  y, mine"), remote) == remote.replace("  y", "  y, mine")


def test_a_changed_list_line_in_code_stays_as_written():
    base = "- one\n    - a\n\n```\n    - x\n```\n"
    remote = "* one\n  * a\n\n```\n    - x\n```\n"
    assert sync._apply_local_edits(base, base.replace("- x", "- y"), remote) == remote.replace("- x", "- y")


@pytest.mark.parametrize("theirs", ["Goals.", "Scope.", "Plan.", "Risks."])
@pytest.mark.parametrize("at", range(5))
def test_a_paragraph_that_arrived_without_an_answer_is_never_written_twice(page_world, at, theirs):
    uri, page, provider = page_world
    parts = ["Goals.", "Scope.", "Plan.", "Risks."]
    _link(page_world, text="\n\n".join(parts) + "\n")
    (doc,) = provider.documents
    parts.insert(at, "My new paragraph.")
    _save(db_uri=uri, page_id=page, text="\n\n".join(parts) + "\n")
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    provider.documents[doc] = provider.documents[doc].replace(theirs, theirs + " Theirs.")
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == provider.documents[doc] and _body(page_world).count("My new paragraph.") == 1


@pytest.mark.parametrize(("removed", "theirs"), [
    (removed, theirs) for removed in ("Goals.", "Scope.", "Plan.", "Risks.") for theirs in ("Goals.", "Scope.", "Plan.", "Risks.")
    if removed != theirs])
def test_a_teammates_edit_beside_a_removal_that_arrived_without_an_answer_is_kept(page_world, removed, theirs):
    uri, page, provider = page_world
    parts = ["Goals.", "Scope.", "Plan.", "Risks."]
    _link(page_world, text="\n\n".join(parts) + "\n")
    (doc,) = provider.documents
    _save(db_uri=uri, page_id=page, text="\n\n".join(part for part in parts if part != removed) + "\n")
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    provider.documents[doc] = provider.documents[doc].replace(theirs, theirs + " Theirs.")
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == provider.documents[doc]
    assert theirs + " Theirs." in _body(page_world) and removed not in _body(page_world)


def test_a_paragraph_they_rewrote_is_not_taken_for_the_one_removed_here():
    base, remote = "Intro\n\nOld plan\n\nEnd\n", "Intro\n\nNew plan\n\nEnd, theirs\n"
    merged = sync._apply_local_edits(base, "Intro\n\nEnd\n", remote)
    assert merged != remote and "plan" not in merged


def test_a_cleared_paragraph_stays_cleared_when_applied():
    base, remote = "Intro\n\nOld plan\n\nEnd\n", "Intro\n\nOld plan, more\n\nAnd another\n\nEnd\n"
    assert "Old plan" not in sync._apply_local_edits(base, "Intro\n\n\n\nEnd\n", remote)


def test_a_merge_takes_each_sides_own_change():
    base, local = "a\n\nb\n\nc\n", "a\n\nb, mine\n\nc\n"
    assert sync._apply_local_edits(base, local, "a\n\nb\n\nc, theirs") == "a\n\nb, mine\n\nc, theirs"
    # They changed the same line and hold all of ours, or changed it another way.
    assert sync._apply_local_edits("a\n", "b\n", "b\nc\n") == "b\nc\n"
    assert sync._apply_local_edits("a\n", "b\n", "c\n") == "b\n"
    assert sync._apply_local_edits("a\n", "", "a\nb\n") == "b\n"


@pytest.mark.parametrize(("text", "other"), [
    ("```\nif a:\n    b\nc\n```", "```\nif a:\n    b\n    c\n```"), ("`a  b`", "`a b`"),
    ("Ship it. Not yet.", "Ship it.\n\nNot yet."),
])
def test_an_edit_of_code_or_of_paragraphs_after_a_lost_answer_is_theirs(page_world, text, other):
    uri, page, provider = page_world
    _link(page_world)
    (doc,) = provider.documents
    _save(db_uri=uri, page_id=page, text=text)
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    provider.documents[doc] = other
    # Whether the two edits also conflict, theirs is the page's text.
    assert _sync(page_world).error is None
    assert _body(page_world) == provider.documents[doc] == other


@pytest.mark.parametrize("approvals", [1, 2])
@pytest.mark.parametrize("arrives", ["before the next create", "during it"])
def test_an_earlier_approvals_late_document_takes_the_new_version(page_world, approvals, arrives):
    uri, page, provider = page_world
    create, late = provider.create_document, {}

    def lost(*, document_id, body, **_):
        late.setdefault(document_id, body)
        raise LinearRefusal("unavailable")

    provider.create_document = lost
    for n in range(approvals):
        _save(db_uri=uri, page_id=page, text=f"Version {n}")
        _approve(page_world)
        assert _sync(page_world).state == "unavailable"
        library_linear.stop(**_args(page_world))
    _save(db_uri=uri, page_id=page, text="Approved last")
    _approve(page_world)
    if arrives == "during it":
        assert _sync(page_world).state == "unavailable"
    provider.documents.update(late)
    provider.create_document = create
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == "Approved last" and list(provider.documents.values()) == ["Approved last"]


@pytest.mark.parametrize("last", ["Version two", "Version three"])
def test_an_earlier_approvals_document_that_arrives_before_the_next_approval_is_no_edit(page_world, last):
    uri, page, provider = page_world
    create, late = provider.create_document, {}

    def lost(*, document_id, body, **_):
        late.setdefault(document_id, body)
        raise LinearRefusal("unavailable")

    provider.create_document = lost
    for text in ("Version one", "Version two"):
        _save(db_uri=uri, page_id=page, text=text)
        _approve(page_world)
        assert _sync(page_world).state == "unavailable"
        library_linear.stop(**_args(page_world))
    provider.documents.update(late)
    provider.create_document = create
    if last != "Version two":
        _save(db_uri=uri, page_id=page, text=last)
    _approve(page_world)
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == last and list(provider.documents.values()) == [last]


def test_a_stop_while_the_images_are_read_sends_none(page_world, factory_home, uploads, monkeypatch):
    from tests.factory.test_library_pasted_images import PNG

    provider = page_world[2]
    image, _ = _picture(page_world, factory_home, PNG)
    _save(db_uri=page_world[0], page_id=page_world[1], text=f"![Chart]({image.link})")
    _approve(page_world)
    prepare = sync.prepare_images

    def stopped(**page):
        files = prepare(**page)
        library_linear.stop(**_args(page_world))
        return files

    monkeypatch.setattr(sync, "prepare_images", stopped)
    assert _sync(page_world).state == "local"
    assert not uploads and not provider.creates


@pytest.mark.parametrize("landed", [True, False])
@pytest.mark.parametrize(("mine", "theirs"), [("", ""), ("", "\n\nTheirs."), ("\n\nMine.", "")])
def test_a_lost_answer_to_a_replaced_image_is_sent_again(page_world, factory_home, uploads, landed, mine, theirs):
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    uri, page, provider = page_world
    provider.respell = lambda body: body.replace("- ", "* ")
    image, file = _picture(page_world, factory_home, PNG)
    _link(page_world, text=f"- one\n- two\n\n![Chart]({image.link})")
    (doc,) = provider.documents
    before = provider.documents[doc]
    file.write_bytes(OTHER_PNG)
    provider.drop_update = True
    assert _sync(page_world).state == "unavailable"
    provider.documents[doc] = (provider.documents[doc] if landed else before) + theirs
    if mine:
        _save(db_uri=uri, page_id=page, text=_body(page_world) + mine)
    for _ in range(3):
        state = _sync(page_world)
    assert state.state == "synced" and provider.documents[doc] == f"* one\n* two\n\n![Chart](<{ASSET}2>)" + mine + theirs
    assert _body(page_world).endswith(mine + theirs) and len(uploads) == 2


def test_a_choice_about_a_document_that_is_gone_says_so(page_world):
    uri, page, provider = page_world
    _link(page_world, text="Common")
    (doc,) = provider.documents
    provider.documents[doc] = "Theirs"
    _save(db_uri=uri, page_id=page, text="Mine")
    state = _sync(page_world)
    assert state.state == "conflict"
    provider.trashed.add(doc)
    for action in ("apply", "discard"):
        with pytest.raises(LinearRefusal, match="document_unavailable"):
            _resolve(page_world, state, action)


def test_an_image_linear_could_not_give_arrives_later(page_world, factory_home, uploads):
    from tests.factory.test_library_pasted_images import PNG

    provider = page_world[2]
    _link(page_world, text="Notes")
    (doc,) = provider.documents
    provider.documents[doc] = f"Notes\n\n![Board](<{ASSET}board>)"
    assert _sync(page_world).state == "synced"
    assert _body(page_world) == provider.documents[doc]
    provider.pasted = {ASSET + "board": PNG}
    for _ in range(3):
        state = _sync(page_world)
    assert state.state == "synced" and "](<../images/" in _body(page_world)
    assert len(list(factory_home.home.rglob("images/*.png"))) == 1
    assert not provider.updates and not uploads


def test_an_image_the_library_cannot_hold_is_asked_for_once(page_world):
    provider = page_world[2]
    _link(page_world, text="Notes")
    (doc,) = provider.documents
    asked = []

    def read(*, url, max_bytes):
        asked.append(url)
        if url.endswith("clip"):
            return b"not an image"
        raise LinearRefusal("too_large")

    provider.read_image = read
    provider.documents[doc] = f"Notes ![Clip](<{ASSET}clip>) ![Big](<{ASSET}big>)"
    for _ in range(3):
        assert _sync(page_world).state == "synced"
    assert asked == [ASSET + "clip", ASSET + "big"] and _body(page_world) == provider.documents[doc]


@pytest.fixture
async def running(page_world, monkeypatch):
    """Start the worker with short pauses. The test's own waits end after five seconds."""
    import asyncio

    from cowork.factory import findings_sync_worker as workers

    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    monkeypatch.setattr(workers, "SCAN_SECONDS", 0.02)
    tasks = []

    def start():
        worker = workers.FindingsSyncWorker(db_uri=page_world[0])
        tasks.append(asyncio.create_task(worker.run()))
        return worker, tasks[-1]

    yield start
    for task in tasks:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def _until(done):
    import asyncio

    async with asyncio.timeout(5):
        while not done():
            await asyncio.sleep(0.01)


async def test_an_image_replaced_while_its_first_upload_runs_still_goes(page_world, factory_home, uploads, monkeypatch, running):
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    uri, page, provider = page_world
    image, file = _picture(page_world, factory_home, PNG)
    _save(db_uri=uri, page_id=page, text=f"![Chart]({image.link})")
    upload = sync.upload_image

    def replaced(**sent):
        file.write_bytes(OTHER_PNG)
        return upload(**sent)

    monkeypatch.setattr(sync, "upload_image", replaced)
    _approve(page_world)
    running()
    await _until(lambda: provider.updates)
    assert uploads == [(image.path, PNG), (image.path, OTHER_PNG)]


async def test_an_image_that_gave_way_to_a_teammate_goes_on_the_next_scan(page_world, factory_home, uploads, monkeypatch, running):
    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    provider = page_world[2]
    image, file = _picture(page_world, factory_home, PNG)
    _link(page_world, text=f"Intro\n\n![Chart]({image.link})")
    (doc,) = provider.documents
    worker, _ = running()
    await _until(lambda: worker.stamps and not worker.syncing)
    upload = sync.upload_image

    def edited(**sent):
        provider.documents[doc] = provider.documents[doc].replace("Intro", "Theirs")
        return upload(**sent)

    monkeypatch.setattr(sync, "upload_image", edited)
    file.write_bytes(OTHER_PNG)
    await _until(lambda: provider.updates)
    assert provider.documents[doc] == f"Theirs\n\n![Chart](<{ASSET}2>)"


async def test_a_quit_ends_an_upload_at_its_next_image(page_world, factory_home, uploads, monkeypatch, running):
    import threading

    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    uri, page, provider = page_world
    first, _ = _picture(page_world, factory_home, PNG)
    second, _ = _picture(page_world, factory_home, OTHER_PNG)
    begun, release = threading.Event(), threading.Event()
    upload = sync.upload_image

    def slow(**sent):
        begun.set()
        release.wait(5)
        return upload(**sent)

    monkeypatch.setattr(sync, "upload_image", slow)
    _save(db_uri=uri, page_id=page, text=f"![a]({first.link}) ![b]({second.link})")
    _approve(page_world)
    worker, task = running()
    await _until(begun.is_set)
    task.cancel()
    await _until(worker.stopping.is_set)
    release.set()
    await _until(task.done)
    assert len(uploads) == 1 and not provider.creates
    # The next start sends the rest, with the first image's address kept.
    assert _sync(page_world).state == "synced" and len(uploads) == 2


async def test_a_quit_ends_the_downloads_at_the_next_image(page_world, running):
    import threading

    from tests.factory.test_library_pasted_images import OTHER_PNG, PNG

    provider = page_world[2]
    _link(page_world, text="Notes")
    (doc,) = provider.documents
    begun, release, asked = threading.Event(), threading.Event(), []

    def slow(*, url, max_bytes):
        asked.append(url)
        begun.set()
        release.wait(5)
        return {f"{ASSET}a": PNG, f"{ASSET}b": OTHER_PNG}[url]

    provider.read_image = slow
    provider.documents[doc] = f"Notes\n\n![a](<{ASSET}a>)\n\n![b](<{ASSET}b>)"
    worker, task = running()
    await _until(begun.is_set)
    task.cancel()
    await _until(worker.stopping.is_set)
    release.set()
    await _until(task.done)
    assert asked == [f"{ASSET}a"] and _body(page_world) == "Notes"
    # The next start asks only for the rest.
    assert _sync(page_world).state == "synced"
    assert asked == [f"{ASSET}a", f"{ASSET}b"] and _body(page_world).count("../images/") == 2


async def test_a_page_that_fails_slowly_waits_from_the_end_of_its_sync(page_world, monkeypatch, running):
    import asyncio
    import time

    from cowork.factory import findings_sync_worker as workers

    monkeypatch.setattr(workers, "RETRY_SECONDS", 0.3)
    monkeypatch.setattr(workers, "due_pages", lambda **_: {"slow": "image_upload_failed", "raises": None})
    spans = {"slow": [], "raises": []}

    def reconcile(*, page_id, **_):
        begun = time.monotonic()
        time.sleep(0.4)
        spans[page_id].append((begun, time.monotonic()))
        if page_id == "raises":
            raise OSError("disk")

    monkeypatch.setattr(workers, "reconcile_page", reconcile)
    running()
    await asyncio.sleep(1.3)
    for runs in spans.values():
        assert len(runs) >= 2 and all(after[0] - before[1] >= 0.29 for before, after in zip(runs, runs[1:]))


def test_the_shutdown_waits_for_a_page_only_after_the_turn_keys_and_the_turns():
    import inspect

    from cowork import server

    # Read from the source, like the other lifespan-order tests.
    source = inspect.getsource(server.lifespan)
    steps = ["findings_sync_task.cancel()", "create_task(_revoke_turn_keys())", "await registry.shutdown()",
             "await revoking_turn_keys", "await _cancel_and_wait(findings_sync_task)", "await app.state.channel_ingress.stop_all()"]
    assert [source.index(step) for step in steps] == sorted(source.index(step) for step in steps)
