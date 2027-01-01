"""The Library margin in the local store, on both standalone comments and tray sends."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from alembic import command

from cowork.factory import engine_plan_go, engine_wrap_up, lineage
from cowork.factory.connection_rules import migration_engine

from cowork.factory.contract import (
    FACTORY_LIBRARY_PASSAGE_WRITER_PATH,
    ERROR_CODE_HEADER,
    FACTORY_LIBRARY_PAGES_PATH,
    FACTORY_LIBRARY_THREAD_PATH,
    FACTORY_LIBRARY_THREADS_PATH,
    FACTORY_SIGNED_IN_HEADER,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_COORDINATOR_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
    FACTORY_TRAY_SEND_PATH,
    TRAY_NOTE_MAX_CHARS,
)
from cowork.factory.library_threads import link_reply, list_threads, prepare_reply
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, LibraryPageRow, LibraryTraySendRow
from cowork.factory.records_delete import delete_all_records
from cowork.factory.schemas import factory_api_markers
from cowork.factory.tray import TrayError
from cowork.factory.write_path import dispose_engines_for, read_transaction, write_transaction
from cowork.factory.tray_native import wake_engine_sends
from tests.factory.test_engine_wrap_up import CREDENTIALS, FakeCode
from tests.factory.test_thread_dispatch import _body
from tests.factory.test_tray_joins import _prompt, _send
from tests.factory.test_tray_routes import _coordinator
from tests.factory.test_tray_screen_evidence import _take_back
from tests.factory.tray_setup import (
    FIRST,
    MAIN,
    OWNER,
    WINDOW,
    WRITER_NAME,
    add_note,
    exit_writer,
    hook,
    hook_capability,
    launch,
    note_body,
    ready_writer,
    send,
    sends,
    set_state,
    tray_events,
    tray_notes,
    write,
    written,
)


@pytest.fixture
def page(*, factory_home, library_api, handoff_held) -> str:
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


def _path(*, page: str, thread: str | None = None) -> str:
    if thread is None:
        return FACTORY_LIBRARY_THREADS_PATH.format(page_id=page)
    return FACTORY_LIBRARY_THREAD_PATH.format(page_id=page, thread_id=thread)


def _comment(*, page: str) -> dict:
    return {
        "text": "Check the second step.", "request_id": str(uuid4()),
        "anchor": note_body(page_id=page)["anchor"],
    }


def test_the_window_reads_which_agent_wrote_a_passage_and_writes_nothing(*, page, library_api, factory_home):
    path = FACTORY_LIBRARY_PASSAGE_WRITER_PATH.format(page_id=page)
    anchor = note_body(page_id=page)["anchor"]
    with read_transaction(db_uri=factory_home.db_uri) as db:
        writer = db.get(LibraryPageRow, page).writer_session_id
    answer = library_api.post(path, headers=WINDOW, json=anchor)
    assert (answer.status_code, answer.json()) == (200, {"session_id": writer}) and writer is not None
    assert library_api.post(path, json=anchor).status_code == 403
    assert library_api.post(path, headers=WINDOW, json={}).status_code == 422
    unknown = FACTORY_LIBRARY_PASSAGE_WRITER_PATH.format(page_id=str(uuid4()))
    assert library_api.post(unknown, headers=WINDOW, json=anchor).status_code == 404
    assert _list(client=library_api, page=page) == []


def _create(*, client, page: str, body: dict | None = None) -> dict:
    response = client.post(_path(page=page), headers=WINDOW, json=body or _comment(page=page))
    assert response.status_code == 201, response.text
    return response.json()


def _list(*, client, page: str) -> list[dict]:
    response = client.get(_path(page=page), headers=WINDOW)
    assert response.status_code == 200, response.text
    return response.json()


def _act(*, client, row: dict, action: str, version: int = 1, expect: int = 200, **fields) -> dict:
    response = client.patch(_path(page=row["page_id"], thread=row["thread_id"]), headers=WINDOW, json={
        "revision": row["revision"], "version": version, "action": action, **fields,
    })
    assert response.status_code == expect, response.text
    if expect != 200:
        assert response.headers[ERROR_CODE_HEADER] == response.json()["detail"]
    return response.json()


def _reply(
    *, client, row: dict, text: str, version: int = 1, expect: int = 200, request_id: str | None = None,
) -> dict:
    response = client.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json={
        "page_id": row["page_id"], "to": "writer", "notes": [],
        "thread_reply": {
            "thread_id": row["thread_id"], "revision": row["revision"], "version": version,
            "text": text, "line": 3, "request_id": request_id or str(uuid4()), "to": "writer",
        },
    })
    assert response.status_code == expect, response.text
    return response.json()


def _typed(*, client, send_id: str) -> None:
    response = client.post(FACTORY_TRAY_DELIVERY_PATH.format(send_id=send_id), headers=MAIN, json=written())
    assert response.json()["state"] == "typed", response.text


def test_the_desktop_can_detect_the_margin_thread_contract():
    assert "library-margin-threads" in factory_api_markers()
    assert FACTORY_LIBRARY_THREADS_PATH == "/api/v1/factory/library/pages/{page_id}/threads"
    assert FACTORY_LIBRARY_THREAD_PATH == FACTORY_LIBRARY_THREADS_PATH + "/{thread_id}"


def test_a_comment_is_local_idempotent_and_survives_reopening_the_database(*, page, library_api, factory_home):
    body = _comment(page=page)
    row = _create(client=library_api, page=page, body=body)
    assert row["thread_id"].startswith("th_")
    assert (row["state"], row["to"], row["send_ids"], row["revision"]) == ("open", "writer", [], 1)
    assert row["returned"] == []
    [entry] = row["entries"]
    assert (entry["author"], entry["text"], entry["send_id"]) == ("user", body["text"], None)
    assert datetime.fromisoformat(entry["created_at"]).tzinfo is not None
    assert _create(client=library_api, page=page, body=body) == row
    conflict = library_api.post(_path(page=page), headers=WINDOW, json={**body, "text": "Other words."})
    assert (conflict.status_code, conflict.json()["detail"]) == (409, "request_conflict")
    dispose_engines_for(db_uri=factory_home.db_uri)
    run_factory_migrations(db_uri=factory_home.db_uri)
    assert _list(client=library_api, page=page) == [row]
    assert factory_home.rows(sql="SELECT owner_user_id, comment FROM library_threads") == [("owner", body["text"])]
    assert factory_home.rows(sql="SELECT * FROM factory_mail") == []
    assert factory_home.rows(sql="SELECT * FROM library_tray_sends") == []
    assert factory_home.rows(sql="SELECT * FROM library_tray_notes") == []
    assert tray_events(db_uri=factory_home.db_uri) == []
    assert not list(factory_home.home.rglob("comments.json"))


def test_thread_owner_and_page_are_both_required(*, page, factory_home, library_api):
    other = write(db_uri=factory_home.db_uri, project="beta", title="Other").page_id
    foreign = write(db_uri=factory_home.db_uri, owner="someone-else", title="Private").page_id
    row = _create(client=library_api, page=page)
    assert _list(client=library_api, page=other) == []
    _act(client=library_api, row={**row, "thread_id": "invalid"}, action="resolve", expect=404)
    assert library_api.get(_path(page=foreign), headers=WINDOW).status_code == 404
    assert library_api.post(_path(page=foreign), headers=WINDOW, json=_comment(page=foreign)).status_code == 404
    assert library_api.post(_path(page=other), headers=WINDOW, json=_comment(page=page)).status_code == 422
    for wrong in (other, foreign):
        _act(client=library_api, row={**row, "page_id": wrong}, action="resolve", expect=404)
        _reply(client=library_api, row={**row, "page_id": wrong}, text="Wrong page", expect=404)
    assert _list(client=library_api, page=page) == [row]


def test_a_page_with_no_writer_defaults_to_its_coordinator(*, page, page_of_kind, library_api):
    source = page_of_kind(kind="source", work_item_id=None)
    assert _create(client=library_api, page=source)["to"] == "coordinator"
    assert _create(client=library_api, page=page)["to"] == "writer"


def test_only_the_window_reads_private_comments_or_changes_them(*, page, library_api):
    row = _create(client=library_api, page=page)
    path = _path(page=page)
    action = _path(page=page, thread=row["thread_id"])
    patch = {"revision": 1, "version": 1, "action": "resolve"}
    no_sign_in = {key: value for key, value in WINDOW.items() if key != FACTORY_SIGNED_IN_HEADER}
    assert library_api.get(path, headers=no_sign_in).json() == [row]
    assert library_api.get(path).status_code == 403
    for method, url, body in (("POST", path, _comment(page=page)), ("PATCH", action, patch)):
        assert library_api.request(method, url, json=body).status_code == 403
        assert library_api.request(method, url, headers=no_sign_in, json=body).status_code == 401
    assert _list(client=library_api, page=page) == [row]


def test_a_server_without_a_desktop_handoff_refuses_threads(*, factory_home, library_api, nothing_held):
    page = write(db_uri=factory_home.db_uri).page_id
    assert library_api.get(_path(page=page), headers=WINDOW).status_code == 403
    assert library_api.post(_path(page=page), headers=WINDOW, json=_comment(page=page)).status_code == 403
    assert library_api.patch(_path(page=page, thread="unknown"), headers=WINDOW, json={
        "revision": 1, "version": 1, "action": "resolve",
    }).status_code == 403


def test_invalid_comments_leave_the_page_alone(*, page, library_api):
    body = _comment(page=page)
    for changes in (
        {"text": "  "}, {"text": "\u202e"}, {"text": "x" * (TRAY_NOTE_MAX_CHARS + 1)}, {"text": ""},
        {"anchor": {**body["anchor"], "quote": ""}}, {"anchor": {**body["anchor"], "version": 2}},
        {"anchor": {**body["anchor"], "quote": "x" * 251, "end_quote": "end"}},
        {"anchor": {**body["anchor"], "block_line": 10**30}}, {"to": "writer"},
    ):
        response = library_api.post(_path(page=page), headers=WINDOW, json={**body, **changes})
        assert response.status_code == 422, response.text
    assert _list(client=library_api, page=page) == []


@pytest.mark.parametrize("sent", [False, True], ids=["comment", "send"])
def test_reanchoring_changes_only_the_thread_and_survives_the_next_edit(*, sent, page, factory_home, library_api):
    body = _comment(page=page)
    if sent:
        ready_writer(db_uri=factory_home.db_uri)
        note = add_note(client=library_api, page_id=page)
        send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
        _typed(client=library_api, send_id=send_id)
    else:
        _create(client=library_api, page=page, body=body)
    [initial] = _list(client=library_api, page=page)
    assert initial["anchor"]["quote"] == "The clock drifts."
    text = FIRST.replace("The clock drifts.", "The clock runs fast.")
    write(db_uri=factory_home.db_uri, markdown=text, base_version=1)
    assert _act(client=library_api, row=initial, action="orphan", expect=422)["detail"] == "stale_passage"
    orphan = _act(client=library_api, row=initial, action="orphan", version=2)
    assert (orphan["state"], orphan["anchor"]["version"]) == ("orphaned", 1)
    assert _list(client=library_api, page=page) == [orphan]
    assert library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page}/versions/1").json()["body_markdown"] == FIRST
    _act(client=library_api, row=initial, action="resolve", version=2, expect=409)
    _reply(client=library_api, row=orphan, text="Wait", version=2, expect=409)
    _act(client=library_api, row=orphan, action="reanchor", version=2, expect=422)
    _act(client=library_api, row=orphan, action="reanchor", version=2, anchor=initial["anchor"], expect=422)
    anchor = note_body(page_id=page, quote="The clock runs fast.", version=2)["anchor"]
    moved = _act(client=library_api, row=orphan, action="reanchor", version=2, anchor=anchor)
    assert (moved["state"], moved["revision"]) == ("open", 3)
    assert moved["anchor"]["quote"] == "The clock runs fast."
    assert moved["entries"] == initial["entries"]
    _act(client=library_api, row=moved, action="reanchor", version=2, anchor=anchor, expect=409)
    write(db_uri=factory_home.db_uri, markdown="\n" + text, base_version=2)
    dispose_engines_for(db_uri=factory_home.db_uri)
    assert _list(client=library_api, page=page) == [moved]
    if sent:
        [old] = sends(client=library_api, page_id=page, open=False)
        assert old["passages"][0]["anchor"] == initial["anchor"]
    else:
        assert _create(client=library_api, page=page, body=body) == moved


@pytest.mark.parametrize("sent", [False, True], ids=["comment", "send"])
@pytest.mark.parametrize("orphaned", [False, True], ids=["open", "orphaned"])
def test_resolve_and_reopen_do_not_resend(*, sent, orphaned, page, factory_home, library_api):
    if sent:
        ready_writer(db_uri=factory_home.db_uri)
        note = add_note(client=library_api, page_id=page)
        send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
        _typed(client=library_api, send_id=send_id)
    else:
        _create(client=library_api, page=page)
    [row] = _list(client=library_api, page=page)
    _act(client=library_api, row=row, action="reopen", expect=409)
    if orphaned:
        row = _act(client=library_api, row=row, action="orphan")
    closed = _act(client=library_api, row=row, action="resolve")
    assert closed["state"] == "resolved"
    assert _list(client=library_api, page=page) == [closed]
    _reply(client=library_api, row=closed, text="Wait", expect=409)
    _act(client=library_api, row=closed, action="orphan", expect=409)
    events = tray_events(db_uri=factory_home.db_uri)
    opened = _act(client=library_api, row=closed, action="reopen")
    assert opened["state"] == "open"
    assert _list(client=library_api, page=page) == [opened]
    assert tray_events(db_uri=factory_home.db_uri) == events
    if sent:
        assert events[-1] == (send_id, "resolved", None, "window")
        assert sends(client=library_api, page_id=page) == []
        assert opened["send_ids"] == [send_id]
    else:
        assert events == []


def test_a_second_delivery_attempt_cannot_fork_the_conversation(*, page, factory_home, library_api):
    ready_writer(db_uri=factory_home.db_uri)
    row = _create(client=library_api, page=page)
    request_id = str(uuid4())
    sent = _reply(client=library_api, row=row, text="Follow up", request_id=request_id)
    # The first attempt committed after the second attempt's initial receipt lookup.
    with write_transaction(db_uri=factory_home.db_uri) as session:
        _, prior = prepare_reply(
            session=session, owner_user_id=OWNER, page_id=page, thread_id=row["thread_id"],
            request_id=request_id, revision=1, version=1, to="writer", text="Follow up",
        )
        assert prior == sent["send_id"]
    conflict = _reply(client=library_api, row=row, text="Different", request_id=request_id, expect=409)
    assert conflict["detail"] == "request_conflict"
    _reply(client=library_api, row=row, text="Another click", expect=409)
    # A linked delivery id can never stand in for a thread id.
    _act(client=library_api, row={**row, "thread_id": prior}, action="resolve", expect=404)
    with write_transaction(db_uri=factory_home.db_uri) as session, pytest.raises(TrayError, match="not_found"):
        link_reply(
            session=session, owner_user_id=OWNER, page_id=page, thread_id=prior,
            request_id=uuid4(), send_id=prior, to="writer", text="Different",
        )
    [group] = _list(client=library_api, page=page)
    assert group["send_ids"] == [prior] and group["revision"] == 2


def test_a_returned_tray_note_stays_in_the_tray_without_a_phantom_thread(*, page, factory_home, library_api):
    ready_writer(db_uri=factory_home.db_uri)
    note = add_note(client=library_api, page_id=page, note=None)
    original = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    [highlight] = _list(client=library_api, page=page)
    assert highlight["entries"] == [] and highlight["anchor"] == note["anchor"]
    delivery = FACTORY_TRAY_DELIVERY_PATH.format(send_id=original)
    result = library_api.post(delivery, headers=MAIN, json={"result": "queued", "reason": "not_delivered"})
    assert result.json()["state"] == "returned"
    assert _list(client=library_api, page=page) == []
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]


def test_resolving_withdraws_the_proposal_to_reopen_an_ended_writer(*, page, factory_home, library_api):
    exit_writer(db_uri=factory_home.db_uri, seq=ready_writer(db_uri=factory_home.db_uri), exit_code=0)
    root = _create(client=library_api, page=page)
    reply = _reply(client=library_api, row=root, text="Review this.")
    assert reply["delivered"] == "proposed"
    [group] = _list(client=library_api, page=page)
    closed = _act(client=library_api, row=group, action="resolve")
    assert closed["state"] == "resolved"
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(AskRow, reply["reopen"]["ask_id"]).state == "withdrawn"
    assert _act(client=library_api, row=closed, action="reopen")["state"] == "open"
    assert sends(client=library_api, page_id=page) == []


def test_reply_to_a_send_joins_it_and_resolve_waits_for_every_delivery(*, page, factory_home, library_api):
    ready_writer(db_uri=factory_home.db_uri)
    note = add_note(client=library_api, page_id=page)
    original = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    [root] = _list(client=library_api, page=page)
    assert (root["thread_id"], root["resolve_wait"]) == (original, "sending")
    assert _act(client=library_api, row=root, action="resolve", expect=409)["detail"] == "delivery_pending"
    _typed(client=library_api, send_id=original)
    set_state(db_uri=factory_home.db_uri, state="needs_you", blocking=True)
    request_id = str(uuid4())
    reply = _reply(client=library_api, row=root, text="Another question", request_id=request_id)
    assert reply["delivered"] == "queued"
    [group] = _list(client=library_api, page=page)
    assert group["send_ids"] == [original, reply["send_id"]]
    assert group["resolve_wait"] == "queued"
    assert _act(client=library_api, row=group, action="resolve", expect=409)["detail"] == "send_queued"
    assert {item["state"] for item in sends(client=library_api, page_id=page)} == {"typed", "queued"}
    # Main removes the queued reply. Its local text stays in the thread.
    delivery = FACTORY_TRAY_DELIVERY_PATH.format(send_id=reply["send_id"])
    removed = library_api.post(delivery, headers=MAIN, json={"result": "removed", "reason": "removed_by_user"})
    assert removed.status_code == 200, removed.text
    [group] = _list(client=library_api, page=page)
    assert group["resolve_wait"] is None
    assert group["entries"][-1]["text"] == "Another question"
    assert group["returned"] == [
        {"send_id": reply["send_id"], "request_id": request_id, "reason": "removed_by_user", "agent_name": WRITER_NAME},
    ]
    assert [row["send_id"] for row in sends(client=library_api, page_id=page, open=False)] == [original]
    assert not tray_notes(client=library_api, page_id=page)
    assert _act(client=library_api, row=group, action="resolve")["state"] == "resolved"


@pytest.mark.parametrize("close", ["sent", "delete_records"])
def test_sending_the_comment_once_keeps_one_entry_and_the_writers_answer(*, page, factory_home, library_api, close):
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the report.", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Saved.")
    set_state(db_uri=factory_home.db_uri, state="idle")
    body = _comment(page=page)
    root = _create(client=library_api, page=page, body=body)
    answer = _reply(client=library_api, row=root, text=body["text"])
    send_id = answer["send_id"]
    _typed(client=library_api, send_id=send_id)
    prompt = "".join(part["text"] for part in answer["parts"])
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="I checked the plan.")
    [group] = _list(client=library_api, page=page)
    assert group["thread_id"] == root["thread_id"]
    assert group["send_ids"] == [send_id]
    assert [(entry["author"], entry["text"], entry["send_id"]) for entry in group["entries"]] == [
        ("user", body["text"], send_id), (WRITER_NAME, "I checked the plan.", send_id),
    ]
    if close == "sent":
        assert library_api.post(FACTORY_TRAY_RESOLVE_PATH.format(send_id=send_id), headers=WINDOW).status_code == 200
    else:
        delete_all_records(db_uri=factory_home.db_uri, user_id=OWNER)
    [closed] = _list(client=library_api, page=page)
    assert closed["state"] == "resolved"
    reopened = _act(client=library_api, row=closed, action="reopen")
    assert reopened["entries"] == group["entries"]
    assert _list(client=library_api, page=page) == [reopened]


def test_archive_and_restore_keep_threads_and_page_deletion_removes_them(*, page, library_api, factory_home):
    ready_writer(db_uri=factory_home.db_uri)
    row = _create(client=library_api, page=page)
    send_id = _reply(client=library_api, row=row, text="A follow-up")["send_id"]
    _typed(client=library_api, send_id=send_id)
    before = _list(client=library_api, page=page)
    assert before[0]["send_ids"] == [send_id]
    path = f"{FACTORY_LIBRARY_PAGES_PATH}/{page}"
    assert library_api.delete(path, headers=WINDOW).status_code == 204
    assert library_api.get(_path(page=page), headers=WINDOW).status_code == 404
    assert library_api.post(f"{path}/restore", headers=WINDOW).status_code == 204
    assert _list(client=library_api, page=page) == before
    assert library_api.delete(path, headers=WINDOW).status_code == 204
    assert library_api.post(f"{path}/delete", headers=WINDOW, json={"keep_file": False}).status_code == 204
    assert factory_home.rows(sql="SELECT * FROM library_threads") == []
    assert factory_home.rows(sql="SELECT * FROM library_thread_replies") == []


@pytest.mark.parametrize("sent", [False, True], ids=["comment", "send"])
def test_confirmed_match_moves_without_losing_the_historical_anchor(sent, page, factory_home, library_api):
    if sent:
        ready_writer(db_uri=factory_home.db_uri)
        note = add_note(client=library_api, page_id=page)
        send(client=library_api, page_id=page, notes=[note]).raise_for_status()
    else:
        _create(client=library_api, page=page)
    [original] = _list(client=library_api, page=page)
    assert (original["matched_version"], original["matched_line"]) == (1, 3)
    write(db_uri=factory_home.db_uri, markdown="\n\n" + FIRST, base_version=1)
    moved = _act(client=library_api, row=original, action="move", version=2, line=5)
    assert moved["anchor"] == original["anchor"]
    assert (moved["matched_version"], moved["matched_line"], moved["revision"]) == (2, 5, 1)
    assert _act(client=library_api, row=original, action="move", version=2, line=5) == moved
    _act(client=library_api, row=original, action="move", version=2, line=3, expect=409)
    _act(client=library_api, row=original, action="move", version=1, line=3, expect=422)
    assert _list(client=library_api, page=page) == [moved]


def _downgrade(*, db_uri, revision):
    config = lineage.factory_alembic_config()
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, revision)
    finally:
        engine.dispose()


@pytest.mark.sqlite_only  # It runs the SQLite lineage.
def test_removing_returned_tray_note_preserves_the_conversations_opening(page, factory_home, library_api):
    ready_writer(db_uri=factory_home.db_uri)
    note = add_note(client=library_api, page_id=page, note="Opening question")
    root = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    _typed(client=library_api, send_id=root)
    [thread] = _list(client=library_api, page=page)
    sent = _reply(client=library_api, row=thread, text="Follow up")
    _typed(client=library_api, send_id=sent["send_id"])
    rows = {row["send_id"]: row for row in sends(client=library_api, page_id=page)}
    assert rows[root]["thread_id"] is None and rows[sent["send_id"]]["thread_id"] == root
    response = library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.format(send_id=root), headers=WINDOW)
    response.raise_for_status()
    [before] = _list(client=library_api, page=page)
    library_api.delete(FACTORY_TRAY_NOTE_PATH.format(note_id=note["note_id"]), headers=WINDOW).raise_for_status()
    [after] = _list(client=library_api, page=page)
    assert before["entries"] == after["entries"]
    assert [entry["text"] for entry in after["entries"]] == ["Opening question", "Follow up"]
    # This store predates opening_text and the original note link has already gone.
    _downgrade(db_uri=factory_home.db_uri, revision="c81f69db204a@5f6b3890b2ed")
    run_factory_migrations(db_uri=factory_home.db_uri)
    assert _list(client=library_api, page=page) == [after]


def test_resolving_recalled_delivery_closes_it_to_subsequent_terminal_prompts(page, factory_home, library_api):
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write a report", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Done")
    set_state(db_uri=factory_home.db_uri, state="idle")
    root = _create(client=library_api, page=page)
    answer = _reply(client=library_api, row=root, text="Check this")
    send_id = answer["send_id"]
    at = datetime.now(UTC)
    report = library_api.post(FACTORY_TRAY_DELIVERY_PATH.format(send_id=send_id), headers=MAIN, json=written(entered_at=at))
    assert report.json()["state"] == "typed"
    returned = _take_back(library_api=library_api, send_id=send_id, at=at + timedelta(milliseconds=50), evidence="fresh")
    assert returned.json()["closed"] is False
    [current] = _list(client=library_api, page=page)
    closed = _act(client=library_api, row=current, action="resolve")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=at + timedelta(seconds=4))
    hook(capability=capability, kind="Stop", last_assistant_message="A new answer", prompt_id="p-1",
         received_at=at + timedelta(seconds=6))
    assert _send(factory_home=factory_home, send_id=send_id).closed_at is not None
    assert _list(client=library_api, page=page) == [closed]


@pytest.mark.sqlite_only  # It runs the SQLite lineage.
def test_removed_thread_reply_stays_out_of_notes_across_downgrade_and_upgrade(page, factory_home, library_api):
    ready_writer(db_uri=factory_home.db_uri, state="needs_you")
    ordinary = add_note(client=library_api, page_id=page, note="ordinary")
    root = _create(client=library_api, page=page)
    sent = _reply(client=library_api, row=root, text="Remove this")
    assert sent["delivered"] == "queued"
    with pytest.raises(RuntimeError, match="outstanding Library thread replies"):
        _downgrade(db_uri=factory_home.db_uri, revision="c81f69db204a@977e2f33a454")
    library_api.post(FACTORY_TRAY_DELIVERY_PATH.format(send_id=sent["send_id"]), headers=MAIN,
                     json={"result": "removed", "reason": "removed_by_user"}).raise_for_status()
    _downgrade(db_uri=factory_home.db_uri, revision="c81f69db204a@977e2f33a454")
    assert factory_home.rows(sql="SELECT note FROM library_tray_notes") == [("ordinary",)]
    run_factory_migrations(db_uri=factory_home.db_uri)
    assert tray_notes(client=library_api, page_id=page) == [ordinary["note_id"]]
    assert _list(client=library_api, page=page) == []


@pytest.mark.parametrize("explicit", [True, False])
def test_send_origin_defaults_to_last_answer_unless_the_reader_explicitly_picked(page, factory_home, library_api, explicit):
    uri = factory_home.db_uri
    exit_writer(db_uri=uri, seq=ready_writer(db_uri=uri), exit_code=0)
    _coordinator(db_uri=uri)
    note = add_note(client=library_api, page_id=page)
    root = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    [original] = list_threads(db_uri=uri, owner_user_id=OWNER, page_id=page)
    body = _body(thread=original, to_explicit=explicit)
    library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=body).raise_for_status()
    moved = library_api.post(FACTORY_TRAY_COORDINATOR_PATH.format(send_id=root), headers=MAIN,
                             json={"attempt_id": "ra_" + "a" * 32})
    moved.raise_for_status()
    with write_transaction(db_uri=uri) as db:
        older = db.get(LibraryTraySendRow, root)
        older.reply, older.answered_at, older.state = "My late answer.", datetime.now(UTC), "answered"
        db.add(older)
    [after] = _list(client=library_api, page=page)
    assert after["to"] == ("writer" if explicit else "coordinator")
    conflict = {**body, "thread_reply": {**body["thread_reply"], "to_explicit": not explicit}}
    assert library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=conflict).status_code == 409


@pytest.mark.parametrize("harness,remove", [("codex_engine", False), ("codex_engine", True), ("anton", True)])
def test_native_reply_waits_for_actual_delivery_or_removal(page, factory_home, library_api, monkeypatch, harness, remove):
    uri = factory_home.db_uri
    launch(db_uri=uri, harness=harness)
    set_state(db_uri=uri, state="working", blocking=True)
    code = FakeCode()
    code.turn_running = False
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    root = _create(client=library_api, page=page)
    queued = _reply(client=library_api, row=root, text="Wait for the question")
    assert queued["delivered"] == "queued"
    [held] = _list(client=library_api, page=page)
    assert held["resolve_wait"] == "queued"
    assert _act(client=library_api, row=held, action="resolve", expect=409)["detail"] == "send_queued"
    direct = library_api.post(FACTORY_TRAY_RESOLVE_PATH.format(send_id=queued["send_id"]), headers=WINDOW)
    assert direct.status_code == 409 and direct.json()["detail"] == "send_queued"
    if remove:
        library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.format(send_id=queued["send_id"]), headers=WINDOW).raise_for_status()
    set_state(db_uri=uri, state="idle")
    wake_engine_sends(db_uri=uri)
    assert len(code.turns) == (0 if remove else 1)
    [released] = _list(client=library_api, page=page)
    assert released["resolve_wait"] is None
    assert _act(client=library_api, row=released, action="resolve")["state"] == "resolved"


def test_typed_hosted_followup_during_a_running_turn_can_resolve(page, factory_home, library_api):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    root = _create(client=library_api, page=page)
    sent = _reply(client=library_api, row=root, text="Follow up")
    delivered = library_api.post(FACTORY_TRAY_DELIVERY_PATH.format(send_id=sent["send_id"]), headers=MAIN, json=written())
    assert delivered.json()["state"] == "next_step"
    [current] = _list(client=library_api, page=page)
    assert current["resolve_wait"] is None
    assert _act(client=library_api, row=current, action="resolve")["state"] == "resolved"
