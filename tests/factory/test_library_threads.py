"""The Library margin in the local store, on both standalone comments and tray sends."""

from datetime import datetime
from uuid import uuid4

import pytest

from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_LIBRARY_PAGES_PATH,
    FACTORY_LIBRARY_THREAD_PATH,
    FACTORY_LIBRARY_THREADS_PATH,
    FACTORY_SIGNED_IN_HEADER,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SEND_PATH,
    TRAY_NOTE_MAX_CHARS,
)
from cowork.factory.library_threads import link_reply, prepare_reply
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow
from cowork.factory.records_delete import delete_all_records
from cowork.factory.schemas import factory_api_markers
from cowork.factory.tray import TrayError
from cowork.factory.write_path import dispose_engines_for, read_transaction, write_transaction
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
