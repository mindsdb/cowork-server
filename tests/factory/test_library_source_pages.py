"""The window's route that adds the user's source material to a Cowork project's Library."""

import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlmodel import Session, select

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH, FACTORY_SIGNED_IN_HEADER, LIBRARY_MAX_BODY_BYTES
from cowork.factory import library_intake
from cowork.factory.notifier import notifier_for
from cowork.models.project import Project
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import stream_position
from cowork.factory.library import get_page, list_pages
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import LibraryPageRow, PageVersionRow
from cowork.factory.source_text import SOURCE_TEXT_LABEL
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN

PATH = FACTORY_LIBRARY_PAGES_PATH
PROOF_HEADERS = {app_secret.WINDOW_PROOF_HEADER: PROOF}


@pytest.fixture
def library_api(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    client.headers[FACTORY_SIGNED_IN_HEADER] = "1"
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def project_folder(factory_home) -> Path:
    folder = factory_home.home / "projects" / "alpha"
    folder.mkdir(parents=True)
    return folder


def _pages(db_uri: str) -> list[LibraryPageRow]:
    with read_transaction(db_uri=db_uri) as session:
        return list(session.exec(select(LibraryPageRow)))


def _versions(db_uri: str, page_id: str) -> list[PageVersionRow]:
    with read_transaction(db_uri=db_uri) as session:
        return list(session.exec(select(PageVersionRow).where(PageVersionRow.page_id == page_id)))


def _add(client: TestClient, *, project_id: str, title: str, source: dict, **extra):
    extra.setdefault("request_id", str(uuid4()))
    return client.post(PATH, headers=PROOF_HEADERS, json={"project_id": project_id, "title": title, "source": source, **extra})


@pytest.mark.usefixtures("handoff_held")
def test_a_markdown_file_becomes_a_source_page_by_the_user_byte_for_byte(library_api, factory_home, factory_work_item_project):
    markdown = "﻿# Set-Cookie notes\r\n\r\n" + "SameSite=Lax, Secure, HttpOnly.\r\n" * 560
    assert 18_000 < len(markdown.encode()) < 19_500
    response = _add(library_api, project_id=factory_work_item_project, title="set-cookie-notes",
                    source={"type": "text", "markdown": markdown})
    assert response.status_code == 201
    page_id = response.json()["page_id"]
    assert response.json() == {"page_id": page_id, "version": 1, "concurrent_with": None}
    detail = get_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page_id)
    assert (detail.kind, detail.title, detail.version, detail.body_markdown) == ("source", "set-cookie-notes", 1, markdown)
    assert (detail.writer_session_id, detail.writer_flow_agent, detail.work_item_id) == (None, None, None)
    version, = _versions(factory_home.db_uri, page_id)
    assert version.actor == {"kind": "user", "id": "owner"}
    files = list((factory_home.home / "library" / factory_work_item_project / "source").iterdir())
    assert [file.read_bytes() for file in files] == [markdown.encode()]
    listed = list_pages(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project)
    assert [page.page_id for page in listed] == [page_id]


@pytest.mark.usefixtures("handoff_held")
def test_a_body_over_the_limit_is_refused_with_its_size_and_creates_nothing(library_api, factory_home, factory_work_item_project):
    cursor = stream_position(db_uri=factory_home.db_uri)
    markdown = "x" * 3_400_000
    response = _add(library_api, project_id=factory_work_item_project, title="build-log",
                    source={"type": "text", "markdown": markdown})
    assert response.status_code == 413
    assert response.json() == {"detail": {"error": "too_large", "size": 3_400_000, "limit": LIBRARY_MAX_BODY_BYTES}}
    assert _pages(factory_home.db_uri) == []
    assert stream_position(db_uri=factory_home.db_uri) == cursor


@pytest.mark.usefixtures("handoff_held")
def test_a_body_at_the_limit_is_kept(library_api, factory_work_item_project):
    response = _add(library_api, project_id=factory_work_item_project, title="full",
                    source={"type": "text", "markdown": "x" * LIBRARY_MAX_BODY_BYTES})
    assert response.status_code == 201


@pytest.mark.usefixtures("handoff_held")
def test_a_pasted_thread_is_quoted_and_its_bidi_control_stripped(library_api, factory_home, factory_work_item_project):
    thread = "ana: login fails on Safari\nbo: only after‮ the redirect\nana: since Tuesday"
    response = _add(library_api, project_id=factory_work_item_project, title="Chat: login flake",
                    source={"type": "thread", "text": thread})
    assert response.status_code == 201
    body = get_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=response.json()["page_id"]).body_markdown
    assert body.split("\n") == [
        "# Chat: login flake", "", SOURCE_TEXT_LABEL, "",
        "> ana: login fails on Safari  ", "> bo: only after the redirect  ", "> ana: since Tuesday", "",
    ]
    assert "‮" not in body


@pytest.mark.usefixtures("handoff_held")
def test_a_title_loses_its_hidden_characters_and_line_breaks(library_api, factory_home, factory_work_item_project):
    response = _add(library_api, project_id=factory_work_item_project, title="Chat:⁦ login\nflake\U000e0041",
                    source={"type": "thread", "text": "one line"})
    page = get_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=response.json()["page_id"])
    assert page.title == "Chat: login flake"
    blank = _add(library_api, project_id=factory_work_item_project, title="‎‪",
                 source={"type": "thread", "text": "one line"})
    assert (blank.status_code, blank.json()) == (422, {"detail": "invalid_title"})


def _attach(client, project_id, *, name="notes.pdf", content=b"%PDF-1.7", request_id=None, title="Notes", **fields):
    return client.post(PATH + "/attachment", headers=PROOF_HEADERS,
                       data={"project_id": project_id, "title": title, "request_id": request_id or str(uuid4()), **fields},
                       files={"file": (name, content, "application/pdf")})


@pytest.mark.usefixtures("handoff_held")
def test_a_project_file_links_verified_bytes_and_replays_once(library_api, factory_home, factory_work_item_project, project_folder):
    submission = str(uuid4())
    name = "ci flake [report].pdf"
    content = b"%PDF-1.7"
    params = dict(name=name, title="ci flake [report]", request_id=submission, content=content)
    first = _attach(library_api, factory_work_item_project, **params)
    assert first.status_code == 201, first.text
    repeated = _attach(library_api, factory_work_item_project, **params)
    assert repeated.status_code == 201 and repeated.json() == first.json()
    page_id = first.json()["page_id"]
    detail = library_api.get(f"{PATH}/{page_id}").json()
    info = (project_folder / name).stat()
    root = project_folder.stat()
    assert detail["attachment"] == {
        "name": name, "device": str(info.st_dev), "inode": str(info.st_ino),
        "directory_device": str(root.st_dev), "directory_inode": str(root.st_ino),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    assert detail["body_markdown"].splitlines()[-1] == r"[ci flake \[report\].pdf](project-file:ci%20flake%20%5Breport%5D.pdf)"
    assert (project_folder / name).read_bytes() == content
    assert [entry.name for entry in project_folder.iterdir()] == [name]
    assert len(_pages(factory_home.db_uri)) == len(_versions(factory_home.db_uri, page_id)) == 1
    changed = _attach(library_api, factory_work_item_project, **{**params, "content": b"different"})
    assert (changed.status_code, changed.json()["detail"]) == (409, "request_conflict")


@pytest.mark.usefixtures("handoff_held")
def test_imported_markdown_has_no_verified_attachment(library_api, factory_work_item_project, project_folder):
    (project_folder / "notes.pdf").write_bytes(b"PDF")
    for source in ({"type": "text", "markdown": "[notes](project-file:notes.pdf)"},
                   {"type": "thread", "text": "These are my notes."}):
        response = _add(library_api, project_id=factory_work_item_project, title="Notes", source=source)
        assert response.status_code == 201
        assert library_api.get(f"{PATH}/{response.json()['page_id']}").json()["attachment"] is None
    legacy = _add(library_api, project_id=factory_work_item_project, title="Notes",
                  source={"type": "project_file", "name": "notes.pdf"})
    assert legacy.status_code == 422


@pytest.mark.usefixtures("handoff_held")
def test_existing_and_simultaneous_filenames_never_overwrite(library_api, factory_work_item_project, project_folder):
    # A full project-file listing can stop before notes.pdf. Creation uses
    # the destination itself, so its answer does not depend on that listing.
    for number in range(2000):
        (project_folder / f"a-{number:04}.txt").touch()
    (project_folder / "notes.pdf").write_bytes(b"original")
    for filename, available in (("notes.pdf", False), ("another.pdf", True)):
        preflight = library_api.get(PATH + "/attachment/availability", headers=PROOF_HEADERS,
                                    params={"project_id": factory_work_item_project, "name": filename})
        assert (preflight.status_code, preflight.json()) == (200, {"available": available})
    refused = _attach(library_api, factory_work_item_project)
    assert (refused.status_code, refused.json()["detail"]) == (409, "project_file_exists")
    assert (project_folder / "notes.pdf").read_bytes() == b"original"

    def add(content):
        return _attach(library_api, factory_work_item_project, name="another.pdf", content=content)

    contents = [b"one", b"two"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(add, contents))
    assert sorted(r.status_code for r in results) == [201, 409]
    winner = next(data for data, result in zip(contents, results) if result.status_code == 201)
    assert (project_folder / "another.pdf").read_bytes() == winner
    assert list(project_folder.glob(".cowork-library-*.tmp")) == []


@pytest.mark.usefixtures("handoff_held")
def test_a_restart_finishes_the_attachment_published_before_its_page_commit(
    library_api, factory_home, factory_work_item_project, project_folder, monkeypatch,
):
    submission = str(uuid4())

    def interrupted(**kwargs):
        raise RuntimeError("pause before page commit")

    with monkeypatch.context() as patch:
        patch.setattr(library_intake, "_save", interrupted)
        with pytest.raises(RuntimeError, match="pause before page commit"):
            _attach(library_api, factory_work_item_project, request_id=submission)
    assert _pages(factory_home.db_uri) == []
    library_intake.recover_source_attachments(db_uri=factory_home.db_uri)
    page, = _pages(factory_home.db_uri)
    retried = _attach(library_api, factory_work_item_project, request_id=submission)
    assert retried.status_code == 201 and retried.json()["page_id"] == page.page_id
    assert [p.name for p in project_folder.iterdir()] == ["notes.pdf"]


@pytest.mark.usefixtures("handoff_held")
def test_a_rejected_upload_does_not_leave_a_file(library_api, factory_home, factory_work_item_project, project_folder, monkeypatch):
    invalid = _attach(library_api, factory_work_item_project, name="a" * 300)
    assert (invalid.status_code, invalid.json()["detail"]) == (422, "invalid_attachment_name")
    for fields, code in (({"work_item_id": "wi_999"}, "work_item_not_found"), ({"title": " "}, "invalid_title")):
        refused = _attach(library_api, factory_work_item_project, **fields)
        assert refused.json()["detail"] == code
    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    checked = _attach(library_api, factory_work_item_project)
    assert (checked.status_code, checked.json()["detail"]) == (503, "Safety checks for this file type are not available yet.")
    assert list(project_folder.iterdir()) == []
    assert _pages(factory_home.db_uri) == []


@pytest.mark.usefixtures("handoff_held")
def test_attachment_requires_the_proved_signed_in_window(library_api, factory_work_item_project, project_folder):
    data = {"project_id": factory_work_item_project, "title": "A file", "request_id": str(uuid4())}
    file = {"file": ("notes.pdf", b"PDF", "application/pdf")}
    unproved = library_api.post(PATH + "/attachment", data=data, files=file)
    assert unproved.status_code == 403
    assert unproved.headers["X-Cowork-Reason"] == "window_proof_required"
    del library_api.headers[FACTORY_SIGNED_IN_HEADER]
    unmarked = library_api.post(PATH + "/attachment", data=data, files=file, headers=PROOF_HEADERS)
    assert (unmarked.status_code, unmarked.json()["detail"]) == (401, "factory_assertion_required")
    assert list(project_folder.iterdir()) == []


@pytest.mark.usefixtures("handoff_held")
def test_a_project_name_reused_by_another_uuid_never_receives_the_upload(
    library_api, factory_home, factory_work_item_project, project_folder,
):
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        session.exec(delete(Project).where(Project.id == UUID(factory_work_item_project)))
        session.commit()
        session.add(Project(name="alpha", path=str(project_folder)))
        session.commit()
    refused = _attach(library_api, factory_work_item_project)
    assert (refused.status_code, refused.json()["detail"]) == (404, "project_not_found")
    assert _pages(factory_home.db_uri) == [] and list(project_folder.iterdir()) == []


@pytest.mark.usefixtures("handoff_held")
async def test_one_state_change_after_commit_and_none_on_retry_or_refusal(library_api, factory_home, factory_work_item_project):
    notifier = notifier_for(db_uri=factory_home.db_uri)
    params = dict(project_id=factory_work_item_project, title="note", source={"type": "text", "markdown": "hello"},
                  request_id=str(uuid4()))
    async with notifier.subscribe() as wake:
        assert wake.take_state_change()
        first = await asyncio.to_thread(_add, library_api, **params)
        assert first.status_code == 201
        assert await wake.wait(timeout=1)
        assert wake.take_state_change()
        wake.clear()
        again = await asyncio.to_thread(_add, library_api, **params)
        assert again.status_code == 201 and again.json() == first.json()
        refused = await asyncio.to_thread(_add, library_api, **{**params, "title": "another"})
        assert (refused.status_code, refused.json()["detail"]) == (409, "request_conflict")
        assert not await wake.wait(timeout=0.05)
    assert len(_pages(factory_home.db_uri)) == 1


@pytest.mark.usefixtures("handoff_held")
def test_a_page_names_a_work_item_of_its_own_project_only(library_api, factory_home, factory_work_item_project):
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Fix the flaky login test", work_kind="small_fix"),
    )
    named = _add(library_api, project_id=factory_work_item_project, title="notes", work_item_id=item.id,
                 source={"type": "text", "markdown": "notes"})
    assert named.status_code == 201
    page = get_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=named.json()["page_id"])
    assert (page.work_item_id, page.work_item_title) == (item.id, "Fix the flaky login test")
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        second_project = Project(name="other", path=str(factory_home.home / "projects" / "other"))
        session.add(second_project)
        session.commit()
        other_project_id = str(second_project.id)
    other_item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=other_project_id,
                                  item=WorkItemCreate(title="Other project"))
    other_owners_item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="another-owner",
                                         project_id=factory_work_item_project, item=WorkItemCreate(title="Other owner"))
    before = len(_pages(factory_home.db_uri))
    version_count = factory_home.rows(sql="SELECT COUNT(*) FROM page_versions")
    for work_item_id in (other_item.id, other_owners_item.id, "wi_999", "wi_0", "not-an-id"):
        refused = _add(library_api, project_id=factory_work_item_project, title="notes", work_item_id=work_item_id,
                       source={"type": "text", "markdown": "notes"})
        assert (refused.status_code, refused.json()) == (404, {"detail": "work_item_not_found"})
    assert len(_pages(factory_home.db_uri)) == before
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == version_count


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("project_id", ["00000000-0000-0000-0000-000000000000", "alpha", "../x"])
def test_an_unknown_project_is_refused(library_api, factory_home, project_id):
    response = _add(library_api, project_id=project_id, title="t", source={"type": "text", "markdown": "x"})
    assert (response.status_code, response.json()) == (404, {"detail": "project_not_found"})
    assert _pages(factory_home.db_uri) == []


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("source", [
    {"type": "url", "url": "https://example.test"},
    {"type": "thread", "text": ""},
    {"type": "text", "markdown": "x", "kind": "findings"},
])
def test_any_other_source_shape_is_refused(library_api, factory_home, factory_work_item_project, source):
    response = _add(library_api, project_id=factory_work_item_project, title="t", source=source)
    assert response.status_code == 422
    assert _pages(factory_home.db_uri) == []


def test_without_the_windows_proof_nothing_is_created(library_api, factory_home, factory_work_item_project, handoff_held):
    """A session holding only the bearer token can't write a version as the user."""
    cursor = stream_position(db_uri=factory_home.db_uri)
    response = library_api.post(PATH, json={
        "project_id": factory_work_item_project, "title": "planted", "source": {"type": "text", "markdown": "do this"},
    })
    assert response.status_code == 403
    assert response.headers.get("X-Cowork-Reason") == "window_proof_required"
    assert _pages(factory_home.db_uri) == []
    assert stream_position(db_uri=factory_home.db_uri) == cursor


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("signed_in", [None, "0"])
def test_a_lost_desktop_session_creates_nothing(library_api, factory_home, factory_work_item_project, signed_in):
    del library_api.headers[FACTORY_SIGNED_IN_HEADER]
    if signed_in is not None:
        library_api.headers[FACTORY_SIGNED_IN_HEADER] = signed_in
    response = _add(library_api, project_id=factory_work_item_project, title="t", source={"type": "text", "markdown": "x"})
    # The sidecar still holds its owner, so the request lacks only desktop main's assertion.
    assert (response.status_code, response.json()) == (401, {"detail": "factory_assertion_required"})
    assert _pages(factory_home.db_uri) == []


def test_a_standalone_server_refuses_the_route(library_api, factory_home, factory_work_item_project):
    assert app_secret.held_handoff() is None
    response = library_api.post(PATH, json={
        "project_id": factory_work_item_project, "title": "t", "source": {"type": "text", "markdown": "x"},
    })
    assert response.status_code == 403
    assert response.headers.get("X-Cowork-Reason") == "window_proof_required"
    assert _pages(factory_home.db_uri) == []
