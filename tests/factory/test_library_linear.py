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
    assert library_linear.stop(**_args(page_world)).state == "local"
    assert library_linear.status(**_args(page_world)).state == "local"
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
            before = columns(connection)
            command.downgrade(config, "b3ad5f1726d4@14b7cf30182e")
            assert before - columns(connection) == {("factory_findings_sync", name) for name in added}
            # The earlier sidecar can't read a page's destination, so the link is kept but no longer runs.
            assert connection.exec_driver_sql("SELECT page_id, enabled FROM factory_findings_sync").fetchall() == [
                (page_world[1], 0)]
            command.upgrade(config, "heads")
            assert columns(connection) == before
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
