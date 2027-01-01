"""Capture and delete a to-do over the desktop API with the launcher's real proof check."""

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from sqlmodel import col, func, select

from cowork import app_secret
from cowork.coding.integrations import DeveloperIntegrationService, WorkspaceError
from cowork.coding.project_models import CodeProject, ProjectConnection
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.factory import todos
from cowork.factory.event_stream import events_after, sse_frame, stream_position
from cowork.factory.library import LibraryError, get_page, list_pages, page_file_path, save_page_version
from cowork.factory.library_contracts import NameFolding
from cowork.factory.models import (
    AgentsViewRow,
    FactoryHostedTab,
    FactoryWorkItemRepositoryRow,
    FactoryWorkItemRow,
    LibraryPageRow,
    LibraryWorkItemFilterRow,
    PageVersionRow,
)
from cowork.factory.snapshot import read_factory_state
from cowork.factory.source_text import SOURCE_TEXT_LABEL
from cowork.factory.start_box import AgentProposal, ProposalRefused, propose_agent
from cowork.factory.todos import add_comment
from cowork.factory.work_item_contracts import (
    ORIGIN_ID_MAX_CHARS, ORIGIN_URL_MAX_CHARS, TODO_TITLE_MAX_CHARS, WorkItemCreate, new_work_item_id,
)
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests._launch_handoff import PROOF
from tests.factory.test_session_end import Store, launch, open_ask
from tests.factory.test_work_item_patch import work_item_api  # noqa: F401 - the fixture
from tests.factory.library_folder_saves import save_and_list


pytestmark = pytest.mark.usefixtures("handoff_held")
TODOS = "/api/v1/factory/work-items/todos"
ITEMS = "/api/v1/factory/work-items"
PROVED = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def _todo_rows(db_uri: str) -> int:
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(func.count()).where(FactoryWorkItemRow.item_type == "todo")).one()


def _capture(client, project_id: str, **fields) -> dict:
    response = client.post(TODOS, headers=PROVED, json={"title": "Fix the flaky login test", "project_id": project_id, **fields})
    assert response.status_code == 201, response.text
    return response.json()


def _note(db_uri: str, todo: dict) -> str:
    return get_page(db_uri=db_uri, owner_user_id="owner", page_id=todo["notes_page_id"]).body_markdown


def test_capture_makes_a_draft_todo_with_the_quoted_note_and_its_origin(work_item_api, factory_home):
    client, item = work_item_api
    origin = {"page_id": item.notes_page_id, "line": 3}
    todo = _capture(
        client, item.project_id, note="Check the retry first.", quote="first line\nsecond line", origin=origin,
        priority=2, due="2026-12-20",
    )
    assert (todo["item_type"], todo["state"], todo["flow_step"], todo["session_ids"], todo["sources"]) == (
        "todo", "draft", None, [], [])
    assert (todo["project_id"], todo["priority"], todo["due"], todo["title"]) == (
        item.project_id, 2, "2026-12-20", "Fix the flaky login test")
    assert todo["origin"] == {"page_id": item.notes_page_id, "session_id": None, "url": None, "line": 3}
    note = _note(factory_home.db_uri, todo)
    assert note == (f"Check the retry first.\n\n{SOURCE_TEXT_LABEL}\n\n> first line  \n> second line\n\n"
                    f"[First title, line 3](library:{item.notes_page_id}#L3)")
    lines = note.splitlines()
    assert SOURCE_TEXT_LABEL in lines and lines[-1] == f"[First title, line 3](library:{item.notes_page_id}#L3)"
    stored = get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=todo["id"])
    assert stored.model_dump(mode="json") == todo
    created = [row for row in events_after(db_uri=factory_home.db_uri, after=0) if row.work_item_id == todo["id"]]
    assert [(row.kind, row.data["item_type"]) for row in created] == [("work_item.created", "todo")]


def test_a_capture_with_neither_note_nor_quote_starts_its_note_with_the_title(work_item_api, factory_home):
    client, item = work_item_api
    plain = _capture(client, item.project_id)
    assert _note(factory_home.db_uri, plain) == "Fix the flaky login test"
    page_only = _capture(client, item.project_id, origin={"page_id": item.notes_page_id})
    assert _note(factory_home.db_uri, page_only) == (
        f"Fix the flaky login test\n\n[First title](library:{item.notes_page_id})")
    session = _capture(client, item.project_id, note="From an agent", origin={"session_id": "s-1"})
    assert (session["origin"]["session_id"], _note(factory_home.db_uri, session)) == ("s-1", "From an agent")
    # A capture's origin carries no added_by: only a work item the coordinator added holds one.
    assert "added_by" not in session["origin"]
    web = _capture(client, item.project_id, quote="a line", origin={"url": "https://example.test/a"})
    assert web["origin"]["url"] == "https://example.test/a"
    assert _note(factory_home.db_uri, web) == f"{SOURCE_TEXT_LABEL}\n\n> a line"


def test_a_capture_takes_every_optional_field_as_null(work_item_api, factory_home):
    """The window sends ``null`` for each field it has no value for, a plain C's capture among them."""
    client, item = work_item_api
    todo = _capture(client, item.project_id, note=None, quote=None, origin=None, due=None, ticket_refs=None)
    assert (todo["origin"], todo["due"], todo["sources"]) == (None, None, [])
    assert _note(factory_home.db_uri, todo) == "Fix the flaky login test"


def test_a_page_title_stays_one_line_of_link_text(work_item_api, factory_home):
    client, item = work_item_api
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(LibraryPageRow, item.notes_page_id).title = "Notes [draft]\nsecond"
    todo = _capture(client, item.project_id, note="n", origin={"page_id": item.notes_page_id, "line": 1})
    assert _note(factory_home.db_uri, todo).splitlines()[-1] == (
        f"[Notes \\[draft\\] second, line 1](library:{item.notes_page_id}#L1)")


def test_a_title_keeps_no_hidden_characters_and_stays_on_one_line(work_item_api, factory_home):
    """A title prefilled from an agent's text reaches the next agent's frame, so it keeps none of the characters
    ``quote_source_text`` strips from the quote."""
    client, item = work_item_api
    todo = _capture(client, item.project_id, title="\u202eFix\U000e0041 the\u2066 login\n\n  test\x07 ")
    assert todo["title"] == "Fix the login test"
    stored = get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=todo["id"])
    assert stored.title == "Fix the login test"
    # With neither a note nor a quote, the clean title starts the note.
    assert _note(factory_home.db_uri, todo) == "Fix the login test"
    longest = _capture(client, item.project_id, title="x" * TODO_TITLE_MAX_CHARS)
    assert len(longest["title"]) == TODO_TITLE_MAX_CHARS


def test_a_page_title_in_the_origin_link_keeps_no_hidden_characters(work_item_api, factory_home):
    client, item = work_item_api
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(LibraryPageRow, item.notes_page_id).title = "\u202eNotes\U000e0041 \u2067page"
    todo = _capture(client, item.project_id, note="n", origin={"page_id": item.notes_page_id, "line": 2})
    assert _note(factory_home.db_uri, todo).splitlines()[-1] == (
        f"[Notes page, line 2](library:{item.notes_page_id}#L2)")


def test_a_note_or_quote_of_whitespace_alone_counts_as_none(work_item_api, factory_home):
    client, item = work_item_api
    blank = _capture(client, item.project_id, note=" \n ", quote="  \n\t")
    assert _note(factory_home.db_uri, blank) == "Fix the flaky login test"
    linked = _capture(client, item.project_id, quote="   ", origin={"page_id": item.notes_page_id, "line": 1})
    assert _note(factory_home.db_uri, linked) == (
        f"Fix the flaky login test\n\n[First title, line 1](library:{item.notes_page_id}#L1)")


def test_an_origin_at_its_bounds_is_kept(work_item_api, factory_home):
    client, item = work_item_api
    session_id = "s" * ORIGIN_ID_MAX_CHARS
    url = "https://example.test/" + "a" * (ORIGIN_URL_MAX_CHARS - len("https://example.test/"))
    assert _capture(client, item.project_id, origin={"session_id": session_id})["origin"]["session_id"] == session_id
    assert _capture(client, item.project_id, origin={"url": url})["origin"]["url"] == url
    assert _capture(client, item.project_id, origin={"url": "http://example.test:8080/a"})["origin"]["url"] == (
        "http://example.test:8080/a")


def test_capture_without_the_proof_writes_nothing(work_item_api, factory_home):
    client, item = work_item_api
    position = stream_position(db_uri=factory_home.db_uri)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        denied = client.post(TODOS, headers=headers, json={"title": "t", "project_id": item.project_id})
        assert (denied.status_code, denied.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert _todo_rows(factory_home.db_uri) == 0
    assert stream_position(db_uri=factory_home.db_uri) == position


@pytest.mark.parametrize("change", [
    {"origin": {"line": 2}},
    {"origin": {"page_id": "PAGE", "line": 0}},
    {"origin": {"url": "ftp://example.test/a"}},
    {"origin": {"url": "javascript:alert(1)"}},
    {"origin": {"url": "https:/no-host"}},
    {"origin": {"page_id": "PAGE", "session_id": "s-1"}},
    {"origin": {"session_id": "s-1", "url": "https://example.test"}},
    {"origin": {"page_id": "PAGE", "url": "https://example.test"}},
    {"origin": {"page_id": "PAGE", "column": 1}},
    {"origin": {}}, {"origin": {"line": None}},
    {"origin": {"session_id": "s" * (ORIGIN_ID_MAX_CHARS + 1)}},
    # Only the coordinator's work_item_create marks a to-do as the coordinator's; the window's capture can't.
    {"origin": {"session_id": "s-1", "added_by": "coordinator"}},
    {"origin": {"page_id": "p" * (ORIGIN_ID_MAX_CHARS + 1)}},
    {"origin": {"url": "https://example.test/" + "a" * (ORIGIN_URL_MAX_CHARS - 20)}},
    {"origin": {"url": "https://user:secret@example.test/a"}},
    {"origin": {"url": "https://user@example.test/a"}},
    {"origin": {"url": "https://:secret@example.test/a"}},
    {"origin": {"url": "https://\\/user:secret@example.test"}},
    {"origin": {"url": "https://example.test:99999/a"}},
    {"ticket_refs": ["eng-12"]}, {"ticket_refs": ["ENG-0"]}, {"ticket_refs": ["ENG-012"]},
    {"ticket_refs": ["ENGINEERING1-2"]}, {"ticket_refs": ["ENG-1234567890"]},
    {"ticket_refs": ["ENG-1", "ENG-2", "ENG-3", "ENG-4"]}, {"ticket_refs": "ENG-12"},
    {"ticket_ref": "ENG-12"},
    {"note": "x" * 20_001}, {"quote": "x" * 20_001},
    {"title": ""}, {"title": " \n\t "}, {"title": "\u202e\u200f\U000e0041\x07"},
    {"title": "x" * (TODO_TITLE_MAX_CHARS + 1)},
    {"priority": 5}, {"due": "12/20/2026"}, {"owner_user_id": "someone"},
])
def test_each_invalid_capture_answers_422_and_writes_nothing(work_item_api, factory_home, change):
    client, item = work_item_api
    if "origin" in change and change["origin"].get("page_id") == "PAGE":
        change = {"origin": {**change["origin"], "page_id": item.notes_page_id}}
    position = stream_position(db_uri=factory_home.db_uri)
    response = client.post(TODOS, headers=PROVED, json={"title": "t", "project_id": item.project_id, **change})
    assert response.status_code == 422, response.text
    assert _todo_rows(factory_home.db_uri) == 0
    assert stream_position(db_uri=factory_home.db_uri) == position


@pytest.mark.parametrize("origin", [r'{"url": "https://example.test/\ud800"}', r'{"session_id": "s\ud800"}'])
def test_an_origin_the_store_cannot_hold_is_refused_and_makes_nothing(work_item_api, factory_home, origin):
    client, item = work_item_api
    before = _todo_rows(factory_home.db_uri)
    body = f'{{"title": "t", "project_id": "{item.project_id}", "origin": {origin}}}'
    refused = client.post(TODOS, headers={**PROVED, "Content-Type": "application/json"}, content=body.encode())

    assert (refused.status_code, _todo_rows(factory_home.db_uri)) == (422, before)


def test_an_origin_page_the_owner_cannot_read_answers_origin_page_unknown(work_item_api, factory_home):
    client, item = work_item_api
    foreign = create_work_item(db_uri=factory_home.db_uri, owner_user_id="another", project_id=item.project_id,
                               item=WorkItemCreate(title="Other owner"))
    position = stream_position(db_uri=factory_home.db_uri)
    for page_id in ("pg_" + "0" * 32, foreign.notes_page_id, "../" + item.notes_page_id):
        response = client.post(TODOS, headers=PROVED, json={
            "title": "t", "project_id": item.project_id, "origin": {"page_id": page_id, "line": 1},
        })
        assert (response.status_code, response.json()) == (422, {"detail": "origin_page_unknown"})
    assert _todo_rows(factory_home.db_uri) == 0
    assert stream_position(db_uri=factory_home.db_uri) == position


def test_an_unknown_project_answers_404(work_item_api, factory_home):
    client, _ = work_item_api
    for project_id in (str(uuid4()), "not-a-uuid"):
        response = client.post(TODOS, headers=PROVED, json={"title": "t", "project_id": project_id})
        assert (response.status_code, response.json()) == (404, {"detail": "project_not_found"})
    assert _todo_rows(factory_home.db_uri) == 0


class _Linear:
    """The Project's Linear connection and the integrations helper's issue read, stubbed at the network edge."""

    def __init__(self, monkeypatch, *, connected: bool = True, answer=None, team: str | None = "ENG") -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.answer = answer
        connections = [ProjectConnection(provider="linear", name="acme")] if connected else []

        def scope(*, db_uri: str, project_id: str):
            return CodeProject(id=project_id, name="alpha", connections=connections), team

        def issue(service, identifier: str, token: str, *, team: str | None = None, include_context: bool = False) -> dict:
            assert not include_context
            self.calls.append((identifier, team))
            if callable(self.answer):
                return self.answer(identifier)
            return self.answer

        # The capture waits 3 s for the lookup, and a loaded runner can take that long to reach the stub, so a
        # lookup the test expects to finish gets 30 s. The timeout test sets its own shorter wait after this.
        monkeypatch.setattr(todos, "TICKET_LOOKUP_SECONDS", 30.0)
        monkeypatch.setattr(todos, "connector_read_scope", scope)
        monkeypatch.setattr(DeveloperIntegrationService, "_connection", lambda service, project, provider, name, exact=False: (
            ProjectConnection(provider=provider, name=name), {"access_token": "test-token"}))
        monkeypatch.setattr(DeveloperIntegrationService, "_linear_issue", issue)


def _unlinked(caplog, level: int = logging.WARNING) -> list[str]:
    return [record.reason for record in caplog.records
            if record.name == "cowork.factory.todos" and record.levelno == level
            and getattr(record, "event", None) == "factory_todo_ticket_unlinked"]


def test_a_matching_ticket_becomes_the_todos_linear_source(work_item_api, monkeypatch):
    client, item = work_item_api
    url = "https://linear.app/acme/issue/ENG-12/fix-the-login-test"
    linear = _Linear(monkeypatch, answer={"id": "issue-1", "identifier": "ENG-12", "url": url, "title": "Login"})
    todo = _capture(client, item.project_id, title="ENG-12 fix the login test", ticket_refs=["ENG-12"])
    assert linear.calls == [("ENG-12", "ENG")]
    assert todo["sources"] == [{"provider": "linear", "ref": "ENG-12", "url": url}]
    assert todo["title"] == "ENG-12 fix the login test"


def test_the_lookup_tries_only_the_teams_words_in_order_and_links_the_first_linear_names(work_item_api, monkeypatch):
    client, item = work_item_api
    url = "https://linear.app/acme/issue/ENG-12/fix-the-export"

    def read(identifier: str):
        if identifier == "ENG-404":
            raise DeveloperItemNotFound("Linear could not find this issue")
        return {"id": "issue-1", "identifier": identifier, "url": url, "title": "Export"}

    linear = _Linear(monkeypatch, answer=read)
    todo = _capture(client, item.project_id, title="Fix the UTF-8 export for ENG-404 and ENG-12",
                    ticket_refs=["UTF-8", "ENG-404", "ENG-12"])
    # UTF-8 is no word of the team's, so it costs no network call; ENG-404 is no issue, so ENG-12 links.
    assert linear.calls == [("ENG-404", "ENG"), ("ENG-12", "ENG")]
    assert todo["sources"] == [{"provider": "linear", "ref": "ENG-12", "url": url}]


@pytest.mark.parametrize(("team", "refs"), [(None, ["ENG-12"]), ("ENG", ["UTF-8", "SHA-256", "NW-128"])])
def test_no_bound_team_or_no_word_of_the_teams_looks_nothing_up(work_item_api, monkeypatch, caplog, team, refs):
    client, item = work_item_api
    linear = _Linear(monkeypatch, team=team, answer={"id": "issue-1", "identifier": "ENG-12", "url": "u"})
    with caplog.at_level(logging.INFO, logger="cowork.factory.todos"):
        todo = _capture(client, item.project_id, ticket_refs=refs)
    assert (todo["sources"], linear.calls, _unlinked(caplog)) == ([], [], [])


def test_a_capture_the_store_refuses_never_calls_linear(work_item_api, factory_home, monkeypatch):
    client, item = work_item_api
    linear = _Linear(monkeypatch, answer={"id": "issue-1", "identifier": "ENG-12", "url": "u"})
    for project_id, origin, expected in (
        (str(uuid4()), None, (404, {"detail": "project_not_found"})),
        (item.project_id, {"page_id": "pg_" + "0" * 32}, (422, {"detail": "origin_page_unknown"})),
    ):
        response = client.post(TODOS, headers=PROVED, json={
            "title": "t", "project_id": project_id, "origin": origin, "ticket_refs": ["ENG-12"],
        })
        assert (response.status_code, response.json()) == expected
    assert linear.calls == []
    assert _todo_rows(factory_home.db_uri) == 0


def test_an_unexpected_lookup_error_logs_its_trace_and_still_makes_the_todo(work_item_api, monkeypatch, caplog):
    client, item = work_item_api

    def read(identifier: str):
        raise TypeError("a changed contract")

    _Linear(monkeypatch, answer=read)
    with caplog.at_level(logging.INFO, logger="cowork.factory.todos"):
        todo = _capture(client, item.project_id, ticket_refs=["ENG-12"])
    assert todo["sources"] == []
    assert _unlinked(caplog, logging.ERROR) == ["TypeError"]
    (record,) = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert record.exc_info is not None and record.exc_info[0] is TypeError


@pytest.mark.parametrize(("connected", "answer", "reason"), [
    (False, None, None),
    (True, DeveloperItemNotFound("Linear could not find this issue"), None),
    (True, WorkspaceError("The connected developer tool is currently unavailable"), "WorkspaceError"),
    (True, httpx.ConnectError("no network"), "ConnectError"),
    (True, {"id": "issue-2", "identifier": "ENG-13", "url": "https://linear.app/acme/issue/ENG-13"}, None),
])
def test_a_ticket_with_no_connection_or_no_match_still_makes_the_todo(
    work_item_api, monkeypatch, caplog, connected, answer, reason,
):
    client, item = work_item_api

    def read(identifier: str):
        if isinstance(answer, Exception):
            raise answer
        return answer

    linear = _Linear(monkeypatch, connected=connected, answer=read)
    with caplog.at_level(logging.INFO, logger="cowork.factory.todos"):
        todo = _capture(client, item.project_id, ticket_refs=["ENG-12"])
    assert todo["sources"] == []
    assert linear.calls == ([("ENG-12", "ENG")] if connected else [])
    # An expected failure is a warning, which the default WARNING level keeps; Linear naming no issue logs nothing.
    assert _unlinked(caplog) == ([reason] if reason else [])


def test_a_ticket_lookup_past_its_limit_still_makes_the_todo(work_item_api, monkeypatch, caplog):
    """The capture stops waiting, and the lookup runs on in a daemon thread that can't hold up the sidecar's exit."""
    client, item = work_item_api
    release = threading.Event()
    daemon: list[bool] = []

    def hang(identifier: str):
        daemon.append(threading.current_thread().daemon)
        release.wait(10)

    linear = _Linear(monkeypatch, answer=hang)
    monkeypatch.setattr(todos, "TICKET_LOOKUP_SECONDS", 0.2)
    started = datetime.now(UTC)
    try:
        with caplog.at_level(logging.INFO, logger="cowork.factory.todos"):
            todo = _capture(client, item.project_id, ticket_refs=["ENG-12"])
    finally:
        release.set()
    assert (datetime.now(UTC) - started).total_seconds() < 5
    assert (todo["sources"], linear.calls, _unlinked(caplog)) == ([], [("ENG-12", "ENG")], ["timeout"])
    assert daemon == [True]


def test_a_coordinator_cannot_propose_an_agent_on_a_todo(work_item_api, factory_home):
    client, item = work_item_api
    todo = _capture(client, item.project_id)
    proposal = AgentProposal(flow_agent="build", work_item_id=todo["id"], start_line="Build it")
    with pytest.raises(ProposalRefused):
        propose_agent(db_uri=factory_home.db_uri, owner="owner", project_id=item.project_id,
                      proposed_by_session_id="coord", proposed_by_name="coord-alpha", proposal=proposal)


# Delete


def _row(db_uri: str, item_id: str) -> FactoryWorkItemRow | None:
    with read_transaction(db_uri=db_uri) as db:
        return db.get(FactoryWorkItemRow, item_id)


def test_delete_removes_the_todo_its_rows_and_its_note(work_item_api, factory_home, add_work_item_project_resources):
    from cowork.coding.project_models import RepositoryResource

    client, item = work_item_api
    db_uri = factory_home.db_uri
    add_work_item_project_resources(RepositoryResource(
        id="remote", name="Server", source_url="https://github.com/example/repository", default_branch="main",
    ))
    todo = _capture(client, item.project_id, note="Unique note words")
    assert todo["repositories"]
    note_file = _note_file(db_uri, todo["notes_page_id"])
    assert note_file.exists()
    before = stream_position(db_uri=db_uri).last_seq
    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    assert (response.status_code, response.content) == (204, b"")
    assert _row(db_uri, todo["id"]) is None
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(LibraryPageRow, todo["notes_page_id"]) is None
        assert not db.exec(select(PageVersionRow).where(PageVersionRow.page_id == todo["notes_page_id"])).all()
        assert not db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == todo["id"])).all()
    assert not note_file.exists()
    (deleted,) = events_after(db_uri=db_uri, after=before)
    assert (deleted.kind, deleted.work_item_id, deleted.data, deleted.session_id) == (
        "work_item.deleted", todo["id"], {"work_item_id": todo["id"]}, None)
    # The work item it came from stays.
    assert get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item.id) == item
    assert client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED).status_code == 404


def _note_file(db_uri: str, page_id: str):
    with read_transaction(db_uri=db_uri) as db:
        return page_file_path(session=db, page=db.get(LibraryPageRow, page_id))


def test_every_reader_of_work_items_and_their_events_reads_on_after_a_delete(work_item_api, factory_home):
    """Its ``work_item.deleted`` stays in the stream, so each reader that keys on a work item's id meets an id the store
    no longer holds. Its earlier events, which hold its titles, go with it."""
    client, item = work_item_api
    db_uri = factory_home.db_uri
    todo = _capture(client, item.project_id, title="Zebra crossing to-do", note="Zebra words")
    assert client.patch(f"{ITEMS}/{todo['id']}", headers=PROVED, json={"priority": 3}).status_code == 200
    assert client.post(f"{ITEMS}/{todo['id']}/done", headers=PROVED).status_code == 200
    assert client.post(f"{ITEMS}/{todo['id']}/reopen", headers=PROVED).status_code == 200
    # Both saved list filters name the to-do.
    assert client.patch(f"/api/v1/factory/library/preferences?project_id={item.project_id}", headers=PROVED,
                        json={"work_item_id": todo["id"]}).json()["work_item_id"] == todo["id"]
    assert client.patch("/api/v1/factory/agents/preferences", headers=PROVED, json={"work_item_id": todo["id"]}).json()[
        "work_item_id"] == todo["id"]
    assert [page.page_id for page in list_pages(db_uri=db_uri, owner_user_id="owner", work_item_id=todo["id"])] == [
        todo["notes_page_id"]]
    assert client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED).status_code == 204

    # The stream and its frames: one row is left of it, which still frames, and no row holds its title.
    events = events_after(db_uri=db_uri, after=0)
    (row,) = [row for row in events if row.work_item_id == todo["id"]]
    assert row.kind == "work_item.deleted"
    assert json.loads(sse_frame(row=row, epoch=1, desktop_owner="owner").split("data: ", 1)[1])["kind"] == row.kind
    assert "Zebra" not in json.dumps([row.data for row in events])
    assert item.id in {row.work_item_id for row in events}
    # The snapshot and its New marks: the to-do is gone, the other item keeps its mark.
    state = read_factory_state(db_uri=db_uri, owner_user_id="owner")
    assert [(entry.id, entry.changed_seq > 0) for entry in state.work_items] == [(item.id, True)]
    assert client.get("/api/v1/factory/state").status_code == 200
    # Search finds neither the to-do nor its note.
    found = client.get("/api/v1/search/factory", params={"q": "Zebra"}, headers=PROVED)
    assert found.status_code == 200
    assert todo["id"] not in found.text and todo["notes_page_id"] not in found.text
    # The Library lists no note for it, and no list keeps a filter on it.
    assert list_pages(db_uri=db_uri, owner_user_id="owner", work_item_id=todo["id"]) == []
    assert todo["notes_page_id"] not in [
        page.page_id for page in list_pages(db_uri=db_uri, owner_user_id="owner", include_trashed=True)]
    assert client.get(f"/api/v1/factory/library/preferences?project_id={item.project_id}").json()["work_item_id"] is None
    assert client.get("/api/v1/factory/agents/preferences").json()["work_item_id"] is None
    with read_transaction(db_uri=db_uri) as db:
        assert not db.exec(select(LibraryWorkItemFilterRow)).all()
        assert db.get(AgentsViewRow, "owner").work_item_id is None


def test_delete_without_the_proof_or_of_an_unknown_item_changes_nothing(work_item_api, factory_home):
    client, item = work_item_api
    todo = _capture(client, item.project_id)
    position = stream_position(db_uri=factory_home.db_uri)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        denied = client.delete(f"{ITEMS}/{todo['id']}", headers=headers)
        assert (denied.status_code, denied.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    foreign = create_work_item(db_uri=factory_home.db_uri, owner_user_id="another", project_id=item.project_id,
                               item=WorkItemCreate(title="Other owner"))
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(FactoryWorkItemRow, foreign.id).item_type = "todo"
    position = stream_position(db_uri=factory_home.db_uri)
    for other_id in (new_work_item_id(), todo["id"].upper(), todo["id"][:8], foreign.id):
        missing = client.delete(f"{ITEMS}/{other_id}", headers=PROVED)
        assert (missing.status_code, missing.json()) == (404, {"detail": "work_item_not_found"}), other_id
    assert _row(factory_home.db_uri, todo["id"]) is not None
    assert _row(factory_home.db_uri, foreign.id) is not None
    assert stream_position(db_uri=factory_home.db_uri) == position


def _hosted_tab(db_uri: str, todo: dict) -> None:
    with write_transaction(db_uri=db_uri) as db:
        db.add(FactoryHostedTab(
            tab_id=str(uuid4()), user_id="owner", project_id=todo["project_id"], harness="claude_code", name="build",
            flow_agent="build", work_item_id=todo["id"], cwd="/w", extra_dirs=[], launch_mode="own_login",
            ultracode=False, state="running", opened_at=datetime.now(UTC), tab_open=True,
        ))


def _set(db_uri: str, todo: dict, **fields) -> None:
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(FactoryWorkItemRow, todo["id"])
        for name, value in fields.items():
            setattr(row, name, value)


def _other_page(db_uri: str, todo: dict) -> None:
    path = f"sources/other-{uuid4().hex}.md"
    with write_transaction(db_uri=db_uri) as db:
        note = db.get(LibraryPageRow, todo["notes_page_id"])
        db.add(LibraryPageRow(**{**note.model_dump(), "page_id": f"pg_{uuid4().hex}", "kind": "sources",
                                 "path": path, "path_key": NameFolding().key(path=path)}))


def _edit_note_file(db_uri: str, todo: dict) -> None:
    _note_file(db_uri, todo["notes_page_id"]).write_text("Words typed in an editor outside Cowork\n", encoding="utf-8")


def _detach_note(db_uri: str, todo: dict) -> None:
    with write_transaction(db_uri=db_uri) as db:
        db.get(LibraryPageRow, todo["notes_page_id"]).work_item_id = None


#: Each thing that keeps a to-do from being deleted, set up as its producer writes it where a test can drive one.
KEEPERS = {
    "work_item": lambda db_uri, todo: _set(db_uri, todo, item_type="work_item"),
    "done": lambda db_uri, todo: _set(db_uri, todo, state="done", closed_reason="done"),
    "launched": lambda db_uri, todo: _set(db_uri, todo, first_launch_id="start-1"),
    "member": lambda db_uri, todo: join_work_item(
        db_uri=db_uri, owner_user_id="owner", work_item_id=todo["id"], session_id="s-joined"),
    "session_record": lambda db_uri, todo: launch(Store(db_uri, todo["project_id"], todo["id"])),
    "hosted_tab": _hosted_tab,
    "ask": lambda db_uri, todo: open_ask(Store(db_uri, todo["project_id"], todo["id"]), None, "work_item_change"),
    "comment": lambda db_uri, todo: add_comment(db_uri=db_uri, owner="owner", work_item_id=todo["id"], body="Keep"),
    "edited_note": lambda db_uri, todo: save_page_version(
        db_uri=db_uri, owner_user_id="owner", page_id=todo["notes_page_id"], base_version=1, markdown="Changed",
        summary=None, save_id="edit-1"),
    "edited_note_file": _edit_note_file,
    "other_page": _other_page,
    "note_of_no_item": lambda db_uri, todo: _detach_note(db_uri, todo),
}


@pytest.mark.parametrize("keeper", list(KEEPERS))
def test_a_todo_that_is_not_removable_stays(work_item_api, factory_home, keeper):
    client, item = work_item_api
    db_uri = factory_home.db_uri
    todo = _capture(client, item.project_id)
    KEEPERS[keeper](db_uri, todo)
    note_file = _note_file(db_uri, todo["notes_page_id"])
    file_body = note_file.read_bytes() if note_file.exists() else None
    position = stream_position(db_uri=db_uri)
    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    assert (response.status_code, response.json()) == (409, {"error": "not_removable"})
    assert _row(db_uri, todo["id"]) is not None
    assert stream_position(db_uri=db_uri) == position
    # The note's file keeps whatever it held, an outside edit included.
    assert (note_file.read_bytes() if note_file.exists() else None) == file_body
    assert get_page(db_uri=db_uri, owner_user_id="owner", page_id=todo["notes_page_id"])


def test_a_work_item_is_not_removable(work_item_api, factory_home):
    client, item = work_item_api
    response = client.delete(f"{ITEMS}/{item.id}", headers=PROVED)
    assert (response.status_code, response.json()) == (409, {"error": "not_removable"})
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id) == item


def test_a_note_file_the_delete_cannot_remove_keeps_every_row(work_item_api, factory_home, monkeypatch):
    from cowork.factory import library_purge

    client, item = work_item_api
    todo = _capture(client, item.project_id)

    def refuse(**_):
        raise OSError("a link on the way")

    monkeypatch.setattr(library_purge, "_remove_page_file", refuse)
    position = stream_position(db_uri=factory_home.db_uri)
    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    assert (response.status_code, response.json()) == (409, {"error": "page_file_unwritable"})
    assert _row(factory_home.db_uri, todo["id"]) is not None
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.exec(select(func.count()).where(col(PageVersionRow.page_id) == todo["notes_page_id"])).one() == 1
    assert stream_position(db_uri=factory_home.db_uri) == position


def test_the_library_still_refuses_to_delete_a_listed_page(factory_home, work_item_api):
    from cowork.factory.library import delete_archived

    _, item = work_item_api
    with pytest.raises(LibraryError, match="not_archived"):
        delete_archived(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=item.notes_page_id, keep_file=False)


def _own_library_folder(db_uri: str, project_id: str, tmp_path) -> Path:
    """Save a notes folder of the person's own as the project's Library folder, as the window's Save does."""
    folder = tmp_path / "Team notes"
    folder.mkdir()
    save_and_list(db_uri=db_uri, owner_user_id="owner", project_id=UUID(project_id), picked=str(folder))
    return folder


def test_a_todo_whose_note_lives_in_the_persons_folder_goes_with_its_file(work_item_api, factory_home, tmp_path):
    """In a project with its own Library folder, a captured to-do's note is a file Cowork made in the folder the
    person picked. Deleting the to-do that never started removes that file with the note, as the store's file goes,
    and leaves no hidden name behind and no marker on any page."""
    client, item = work_item_api
    folder = _own_library_folder(factory_home.db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(factory_home.db_uri, todo["notes_page_id"])
    assert note_file.is_relative_to(folder) and note_file.exists()

    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert response.status_code == 204, response.text
    assert _row(factory_home.db_uri, todo["id"]) is None
    assert not note_file.exists()
    assert [entry.name for entry in note_file.parent.iterdir() if entry.name.startswith(".")] == []


@pytest.mark.parametrize("away", [False, True], ids=["there", "away"])
def test_a_todo_whose_note_file_the_save_found_in_the_persons_folder_goes_and_leaves_the_file(
    work_item_api, factory_home, tmp_path, away,
):
    """The person copied Cowork's store files, a to-do's note among them, into their notes repository before they
    saved it as the project's Library folder, so the Save found the note's file at its path, holding its head, and
    the file is the person's. Deleting the to-do that never started removes the to-do and its note's records and
    leaves the file byte for byte, which no later listing lists again, also while the folder is away, as on a drive
    the person unplugged."""
    client, item = work_item_api
    db_uri = factory_home.db_uri
    todo = _capture(client, item.project_id)
    in_store = _note_file(db_uri, todo["notes_page_id"])
    with read_transaction(db_uri=db_uri) as db:
        path = db.get(LibraryPageRow, todo["notes_page_id"]).path
    folder = tmp_path / "Team notes"
    committed = folder / path
    committed.parent.mkdir(parents=True)
    committed.write_bytes(in_store.read_bytes())
    save_and_list(db_uri=db_uri, owner_user_id="owner", project_id=UUID(item.project_id), picked=str(folder))
    before = (committed.stat().st_ino, committed.read_bytes())
    if away:
        folder.rename(tmp_path / "Team notes (away)")

    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    if away:
        (tmp_path / "Team notes (away)").rename(folder)

    assert response.status_code == 204, response.text
    assert _row(db_uri, todo["id"]) is None
    assert (committed.stat().st_ino, committed.read_bytes()) == before
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == [(path,)]
    assert [entry.name for entry in committed.parent.iterdir() if entry.name.startswith(".")] == []


def test_an_edit_of_the_note_file_that_lands_after_the_check_stays_with_its_todo(
    work_item_api, factory_home, tmp_path, monkeypatch,
):
    """The person's editor, a pull or a sync writes the to-do's note file in the person's folder right after the
    delete checked it. The delete removes a file there only while it still holds the capture's version, checked on
    the very file it would unlink, so the edit stays byte for byte, the to-do and its note stay, the answer is 409
    ``not_removable``, and the note keeps no marker."""
    from cowork.factory import library_purge

    client, item = work_item_api
    _own_library_folder(factory_home.db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(factory_home.db_uri, todo["notes_page_id"])
    remove = library_purge._remove_page_file

    def edited_first(**options):
        note_file.write_text("Words typed in an editor outside Cowork\n", encoding="utf-8")
        return remove(**options)

    monkeypatch.setattr(library_purge, "_remove_page_file", edited_first)
    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert (response.status_code, response.json()) == (409, {"error": "not_removable"})
    assert note_file.read_text(encoding="utf-8") == "Words typed in an editor outside Cowork\n"
    assert _row(factory_home.db_uri, todo["id"]) is not None
    with read_transaction(db_uri=factory_home.db_uri) as db:
        note = db.get(LibraryPageRow, todo["notes_page_id"])
        assert (note.set_aside_root, note.set_aside_path) == (None, None)
    assert [entry.name for entry in note_file.parent.iterdir() if entry.name.startswith(".")] == []


def test_a_todo_whose_note_file_is_out_of_reach_while_the_persons_folder_is_away_stays(
    work_item_api, factory_home, tmp_path,
):
    """While the project's own Library folder is away, as on a drive the person unplugged, the to-do's note file is
    out of reach, not gone, so the delete keeps the to-do and its note and answers 409 ``not_removable``. With the
    folder back, the delete removes both."""
    client, item = work_item_api
    folder = _own_library_folder(factory_home.db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(factory_home.db_uri, todo["notes_page_id"])
    away = folder.with_name("Team notes (drive away)")
    folder.rename(away)

    refused = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    away.rename(folder)
    deleted = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert (refused.status_code, refused.json()) == (409, {"error": "not_removable"})
    assert deleted.status_code == 204, deleted.text
    assert not note_file.exists()


class _Crash(BaseException):
    """Stands in for the sidecar's process ending at this point: no ``except Exception`` of the delete runs, as none
    does when the process ends."""


def _note_marker(db_uri: str, page_id: str) -> tuple[str, str] | None:
    """What the note's marker records, its Library folder and the hidden file's path there, or None."""
    with read_transaction(db_uri=db_uri) as db:
        note = db.get(LibraryPageRow, page_id)
        return None if note is None or note.set_aside_root is None else (note.set_aside_root, note.set_aside_path)


def _hidden(folder: Path) -> list[str]:
    """Every file under a delete's hidden name below ``folder``."""
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob(".cowork-purge-*.purge"))


@pytest.mark.parametrize("held", ["version", "edit"])
def test_a_todo_delete_after_a_crash_that_left_its_note_aside_gives_the_note_back_before_its_row_goes(
    work_item_api, factory_home, tmp_path, monkeypatch, held,
):
    """A to-do's delete moves its note's file in the person's folder under a hidden name, and the sidecar ends before
    it settles the file, as a crash ends it. An edit may have landed in the file between the delete's check and its
    move. The next start runs while the folder is away, so the marker stays. The person deletes the to-do again
    before a later start: the delete's first write gives the note's file back at its name first. A file that holds
    the capture's version goes with the to-do. An edit stays at the note's name with its to-do, and the answer is 409
    ``not_removable``. No hidden name and no marker are left."""
    from cowork.factory import library, library_purge

    client, item = work_item_api
    db_uri = factory_home.db_uri
    folder = _own_library_folder(db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(db_uri, todo["notes_page_id"])
    words = "Words typed in an editor outside Cowork\n"
    remove = library_purge._remove_if_stored

    def edited_then_moved(**options):
        if held == "edit":
            note_file.write_text(words, encoding="utf-8")
        return remove(**options)

    def crash(**_):
        raise _Crash

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_remove_if_stored", edited_then_moved)
        patch.setattr(library_purge, "_settle_set_aside", crash)
        with pytest.raises(_Crash):
            todos.delete_todo(db_uri=db_uri, owner="owner", work_item_id=todo["id"])
    assert not note_file.exists() and len(_hidden(folder)) == 1
    marker = _note_marker(db_uri, todo["notes_page_id"])
    assert marker is not None
    away = folder.with_name("Team notes (drive away)")
    folder.rename(away)
    library.recover_pending_pages(db_uri=db_uri)
    away.rename(folder)
    assert _note_marker(db_uri, todo["notes_page_id"]) == marker

    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    if held == "edit":
        assert (response.status_code, response.json()) == (409, {"error": "not_removable"})
        assert note_file.read_text(encoding="utf-8") == words
        assert _row(db_uri, todo["id"]) is not None
    else:
        assert response.status_code == 204, response.text
        assert not note_file.exists()
        assert _row(db_uri, todo["id"]) is None
    assert _note_marker(db_uri, todo["notes_page_id"]) is None
    assert _hidden(folder) == []


def test_a_todo_delete_whose_put_back_failed_gives_the_edit_back_at_the_next_delete(
    work_item_api, factory_home, tmp_path, monkeypatch,
):
    """The person's editor saves the note's file right after the delete's check, so the delete moves an edit aside,
    and its put-back fails, as on a full drive (ENOSPC). The answer is 409 ``page_file_unwritable``, and the edit
    stays under the hidden name the note's marker records. The next delete gives the edit back at the note's name in
    its first write, then finds it isn't the capture's version, so the to-do stays with its edit, the answer is 409
    ``not_removable``, and no marker or hidden name is left."""
    import errno

    from cowork.factory import library_purge

    client, item = work_item_api
    db_uri = factory_home.db_uri
    folder = _own_library_folder(db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(db_uri, todo["notes_page_id"])
    words = "Words typed in an editor outside Cowork\n"
    remove = library_purge._remove_page_file

    def edited_first(**options):
        note_file.write_text(words, encoding="utf-8")
        return remove(**options)

    def full_drive(**_):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_remove_page_file", edited_first)
        patch.setattr(library_purge, "_publish_set_aside", full_drive)
        refused = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    assert (refused.status_code, refused.json()) == (409, {"error": "page_file_unwritable"})
    assert not note_file.exists() and len(_hidden(folder)) == 1
    assert _note_marker(db_uri, todo["notes_page_id"]) is not None

    retried = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert (retried.status_code, retried.json()) == (409, {"error": "not_removable"})
    assert note_file.read_text(encoding="utf-8") == words
    assert _row(db_uri, todo["id"]) is not None
    assert _note_marker(db_uri, todo["notes_page_id"]) is None
    assert _hidden(folder) == []


def test_a_todo_delete_whose_move_was_refused_goes_once_the_folder_lets_it(
    work_item_api, factory_home, tmp_path, monkeypatch,
):
    """The note's folder refuses the delete's move, as a read-only folder answers EACCES, so the answer is 409
    ``page_file_unwritable`` and nothing moved. The delete's marker clears right away, since no file sits under its
    hidden name, so the next delete, once the folder lets it, removes the to-do and its note's file."""
    import errno

    from cowork.factory import library_purge

    client, item = work_item_api
    db_uri = factory_home.db_uri
    folder = _own_library_folder(db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(db_uri, todo["notes_page_id"])

    def read_only(*_arguments):
        raise OSError(errno.EACCES, "Permission denied")

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "dir_rename", read_only)
        refused = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)
    assert (refused.status_code, refused.json()) == (409, {"error": "page_file_unwritable"})
    assert note_file.exists() and _hidden(folder) == []
    assert _note_marker(db_uri, todo["notes_page_id"]) is None

    deleted = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert deleted.status_code == 204, deleted.text
    assert not note_file.exists()
    assert _row(db_uri, todo["id"]) is None


def test_a_todo_delete_refuses_while_its_notes_hidden_file_is_elsewhere_until_a_start_gives_it_back(
    work_item_api, factory_home, tmp_path, monkeypatch,
):
    """A crash left the note's file under the delete's hidden name, and the person then moves that hidden file into
    another folder. The next delete looks for it only where the note's marker records it, so it refuses with 409
    ``page_file_unwritable`` and keeps everything. The sidecar's next start walks the Library folder and gives the
    file back as a visible file where the person put it, and the delete after it removes the to-do."""
    from cowork.factory import library, library_purge

    client, item = work_item_api
    db_uri = factory_home.db_uri
    folder = _own_library_folder(db_uri, item.project_id, tmp_path)
    todo = _capture(client, item.project_id)
    note_file = _note_file(db_uri, todo["notes_page_id"])
    captured = note_file.read_bytes()

    def crash(**_):
        raise _Crash

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_settle_set_aside", crash)
        with pytest.raises(_Crash):
            todos.delete_todo(db_uri=db_uri, owner="owner", work_item_id=todo["id"])
    [hidden] = _hidden(folder)
    elsewhere = folder / "Elsewhere"
    elsewhere.mkdir()
    (folder / hidden).rename(elsewhere / Path(hidden).name)
    marker = _note_marker(db_uri, todo["notes_page_id"])

    refused = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert (refused.status_code, refused.json()) == (409, {"error": "page_file_unwritable"})
    assert _row(db_uri, todo["id"]) is not None
    assert _note_marker(db_uri, todo["notes_page_id"]) == marker
    library.recover_pending_pages(db_uri=db_uri)
    assert _note_marker(db_uri, todo["notes_page_id"]) is None
    assert {path.name: path.read_bytes() for path in elsewhere.iterdir()} == {note_file.name: captured}

    deleted = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert deleted.status_code == 204, deleted.text
    assert _row(db_uri, todo["id"]) is None
    assert {path.name: path.read_bytes() for path in elsewhere.iterdir()} == {note_file.name: captured}
    assert _hidden(folder) == []


def test_a_todo_captured_before_the_folders_save_takes_its_notes_store_copy_too(
    work_item_api, factory_home, tmp_path,
):
    """A to-do captured before the person saved the project's own Library folder has its note's file copied there
    by the Save, and the earlier file stays in the store's Library folder, which nothing reads. Deleting the to-do
    removes both."""
    client, item = work_item_api
    db_uri = factory_home.db_uri
    todo = _capture(client, item.project_id)
    in_store = _note_file(db_uri, todo["notes_page_id"])
    assert in_store.exists()
    folder = _own_library_folder(db_uri, item.project_id, tmp_path)
    note_file = _note_file(db_uri, todo["notes_page_id"])
    assert note_file.is_relative_to(folder) and note_file.exists() and in_store.exists()

    response = client.delete(f"{ITEMS}/{todo['id']}", headers=PROVED)

    assert response.status_code == 204, response.text
    assert not note_file.exists()
    assert not in_store.exists()
