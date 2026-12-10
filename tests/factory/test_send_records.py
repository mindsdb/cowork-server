"""Text sends: desktop main's record of the user's text from Chat or the
coordinator's panel, the writer's answer to each write, the typed mark on
the prompt that carried the text, the Send now redirect, the start read and
the records delete."""

import hashlib
from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import select

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof
from cowork.factory import events
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_QUEUED_SENDS_PATH,
    FACTORY_SEND_RECORD_PATH,
    HostedTabExit,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, FactorySendRecordRow
from cowork.factory.records import read_interventions
from cowork.factory.records_delete import delete_agent_records, delete_all_records
from cowork.factory.write_path import read_transaction
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    WRITER_NAME,
    add_note,
    hook,
    hook_capability,
    launch,
    ready_writer,
    recorded_writer,
    send,
    set_state,
    spawn,
    write,
)

RECORD = "rec_" + "0" * 32
OTHER_RECORD = "rec_" + "1" * 32
TEXT = "Run the flaky login test again."


@pytest.fixture
def store(*, factory_home, library_api, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def writer(*, store) -> int:
    return ready_writer(db_uri=store.db_uri)


def _put(*, client, body: dict, record_id: str = RECORD, headers=MAIN):
    return client.put(FACTORY_SEND_RECORD_PATH.replace("{record_id}", record_id), json=body, headers=headers)


def _queued(*, text: str = TEXT, session_id: str = WRITER, box: str = "chat_view", **fields) -> dict:
    return {"state": "queued", "session_id": session_id, "box": box, "text": text, **fields}


def _written(*, entered_at: datetime | None = None, **fields) -> dict:
    return {
        "state": "written", "session_id": WRITER, "box": "chat_view",
        "entered_at": (entered_at or datetime.now(UTC)).isoformat(), **fields,
    }


def _closed(*, state: str, reason: str | None = None, box: str = "chat_view") -> dict:
    body = {"state": state, "session_id": WRITER, "box": box}
    return body if reason is None else {**body, "reason": reason}


def _record(*, store, record_id: str = RECORD) -> FactorySendRecordRow | None:
    with read_transaction(db_uri=store.db_uri) as session:
        return session.get(FactorySendRecordRow, record_id)


def _records(*, store) -> list[str]:
    with read_transaction(db_uri=store.db_uri) as session:
        return list(session.exec(select(FactorySendRecordRow.record_id)).all())


def _sha256(*, text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_a_queued_write_to_an_idle_writer_answers_to_type_and_keeps_the_text(*, store, library_api, writer):
    response = _put(client=library_api, body=_queued())
    assert response.status_code == 200, response.text
    answer = response.json()
    assert {key: answer[key] for key in ("delivered", "harness", "writer_state", "asked_since_prompt",
                                         "recent_prompts")} == {
        "delivered": "to_type", "harness": "claude_code", "writer_state": "idle", "asked_since_prompt": False,
        "recent_prompts": [],
    }
    record = answer["record"]
    assert {key: record[key] for key in ("record_id", "session_id", "agent_name", "box", "state", "reason", "text",
                                         "written_at")} == {
        "record_id": RECORD, "session_id": WRITER, "agent_name": WRITER_NAME, "box": "chat_view", "state": "queued",
        "reason": None, "text": TEXT, "written_at": None,
    }
    stored = _record(store=store)
    assert (stored.owner_user_id, stored.harness, stored.writer_state, stored.launch_seq) == (
        OWNER, "claude_code", "idle", writer,
    )


@pytest.mark.parametrize(("state", "reason"), [
    ("needs_you", "needs_you"),
    ("starting", "no_input_state"),
    ("interrupted", "stopped"),
])
def test_a_queued_write_to_a_writer_that_takes_no_text_yet_holds_it_with_the_reason(
    *, store, library_api, writer, state, reason,
):
    set_state(db_uri=store.db_uri, state=state)
    answer = _put(client=library_api, body=_queued()).json()
    assert (answer["delivered"], answer["writer_state"], answer["record"]["state"], answer["record"]["reason"]) == (
        "queued", None, "queued", reason,
    )
    assert answer["record"]["text"] == TEXT
    # The release check that finds the writer idle clears the hold.
    set_state(db_uri=store.db_uri, state="idle")
    again = _put(client=library_api, body=_queued()).json()
    assert (again["delivered"], again["record"]["reason"]) == ("to_type", None)


@pytest.mark.parametrize(("state", "delivered", "writer_state"), [
    ("starting", "to_type", "working"),
    # Desktop main never types a Send now into a dialog, nor into a writer that waits for Resume.
    ("needs_you", "queued", None),
    ("failed", "queued", None),
    ("interrupted", "queued", None),
])
def test_send_now_types_a_text_send_through_no_input_state_but_not_a_dialog_or_a_resume_wait(
    *, store, library_api, writer, state, delivered, writer_state,
):
    set_state(db_uri=store.db_uri, state=state)
    answer = _put(client=library_api, body=_queued(send_now=True)).json()
    assert (answer["delivered"], answer["writer_state"]) == (delivered, writer_state)


def test_an_edit_writes_the_queued_records_new_text(*, store, library_api, writer):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    edited = _put(client=library_api, body=_queued(text="Run only the login test.")).json()
    assert (edited["record"]["text"], edited["record"]["state"]) == ("Run only the login test.", "queued")
    assert _record(store=store).text == "Run only the login test."


def test_a_queued_write_once_the_writers_terminal_is_gone_closes_the_record(*, store, library_api, writer):
    record_exit(db_uri=store.db_uri, session_id=WRITER, exited=HostedTabExit(quitting=False, pid=4242))
    answer = _put(client=library_api, body=_queued()).json()
    assert (answer["delivered"], answer["record"]["state"], answer["record"]["text"]) == (None, "tab_gone", None)
    assert _record(store=store).text is None
    # The same final state again answers the record as it stands; any other write is refused.
    again = _put(client=library_api, body=_closed(state="tab_gone"))
    assert (again.status_code, again.json()["record"]["state"]) == (200, "tab_gone")
    refused = _put(client=library_api, body=_queued())
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_closed"})
    assert refused.headers[ERROR_CODE_HEADER] == "send_record_closed"


def test_a_written_write_keeps_only_the_texts_digest_and_answers_a_repeat_as_it_stands(
    *, store, library_api, writer,
):
    _put(client=library_api, body=_queued())
    entered = datetime.now(UTC) - timedelta(seconds=1)
    response = _put(client=library_api, body=_written(entered_at=entered))
    assert response.status_code == 200, response.text
    record = response.json()["record"]
    assert (record["state"], record["text"], record["reason"]) == ("written", None, None)
    assert datetime.fromisoformat(record["written_at"]) == entered
    assert response.json()["delivered"] is None
    stored = _record(store=store)
    assert (stored.text, stored.text_sha256, stored.text_length, stored.writer_state) == (
        None, _sha256(text=TEXT), len(TEXT), "idle",
    )
    repeat = _put(client=library_api, body=_written(entered_at=entered + timedelta(seconds=3)))
    assert (repeat.status_code, repeat.json()["record"]) == (200, record)
    for body in (_queued(), _closed(state="removed", reason="removed_by_user"), _closed(state="tab_gone")):
        refused = _put(client=library_api, body=body)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed"), body


def test_a_written_time_from_the_future_is_read_as_now(*, store, library_api, writer):
    _put(client=library_api, body=_queued())
    record = _put(client=library_api, body=_written(entered_at=datetime.now(UTC) + timedelta(days=1))).json()["record"]
    assert datetime.fromisoformat(record["written_at"]) <= datetime.now(UTC)


@pytest.mark.parametrize("reason", ["removed_by_user", "restarted", "switched_accounts", "not_delivered"])
def test_removed_closes_a_queued_record_and_drops_its_text(*, store, library_api, writer, reason):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    removed = _put(client=library_api, body=_closed(state="removed", reason=reason)).json()["record"]
    assert (removed["state"], removed["reason"], removed["text"]) == ("removed", reason, None)
    again = _put(client=library_api, body=_closed(state="removed", reason=reason))
    assert (again.status_code, again.json()["record"]) == (200, removed)


@pytest.mark.parametrize("state", ["queued", "tab_gone"])
def test_not_delivered_closes_a_record_only_as_removed(*, store, library_api, writer, state):
    """Desktop main closes a record ``removed`` with ``not_delivered`` when Cowork's typing stopped after its
    first key; no other write gives it."""
    _put(client=library_api, body=_queued(), record_id=OTHER_RECORD)
    body = {**(_queued() if state == "queued" else _closed(state=state)), "reason": "not_delivered"}
    refused = _put(client=library_api, body=body, record_id=OTHER_RECORD)
    assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"})
    assert refused.headers[ERROR_CODE_HEADER] == "invalid_argument"
    stored = _record(store=store, record_id=OTHER_RECORD)
    assert (stored.state, stored.reason, stored.text) == ("queued", None, TEXT)


def test_tab_gone_closes_a_queued_record_and_drops_its_text(*, store, library_api, writer):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    gone = _put(client=library_api, body=_closed(state="tab_gone")).json()["record"]
    assert (gone["state"], gone["reason"], gone["text"]) == ("tab_gone", None, None)


@pytest.mark.parametrize("held", [True, False], ids=["handoff", "no-handoff"])
def test_the_send_record_routes_need_the_window_proof_and_a_refused_write_records_nothing(
    *, factory_home, library_api, request, held,
):
    request.getfixturevalue("handoff_held" if held else "nothing_held")
    run_factory_migrations(db_uri=factory_home.db_uri)
    ready_writer(db_uri=factory_home.db_uri)
    for headers in ({}, {key: value for key, value in MAIN.items() if key != app_secret.WINDOW_PROOF_HEADER}):
        refused = _put(client=library_api, body=_queued(), headers=headers)
        assert (refused.status_code, refused.json()) == (403, {"detail": WindowProof.REFUSAL})
        # Where no hand-off is held the proof can't be checked, and the read answers as the tray's reads do.
        read = library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=headers)
        assert (read.status_code, read.json()) == (
            (403, {"detail": WindowProof.REFUSAL}) if held else (200, {"tray": [], "records": []})
        )
    assert _records(store=factory_home) == []


def test_a_send_record_write_needs_the_launch_app_secret(*, store, library_api, writer):
    refused = _put(client=library_api, body=_queued(), headers=WINDOW)
    assert (refused.status_code, refused.json()) == (403, {"detail": "app_secret_required"})
    assert _records(store=store) == []


def test_a_session_the_owner_does_not_hold_is_not_found(*, store, library_api, writer):
    launch(db_uri=store.db_uri, session_id="someone-elses", owner="someone-else")
    for session_id in ("someone-elses", "no-such-session"):
        refused = _put(client=library_api, body=_queued(session_id=session_id))
        assert (refused.status_code, refused.json()) == (404, {"detail": "not_found"})
        assert refused.headers[ERROR_CODE_HEADER] == "not_found"
    # Only a queued write makes a record.
    for body in (_written(), _closed(state="tab_gone"), _closed(state="removed", reason="restarted")):
        refused = _put(client=library_api, body=body)
        assert (refused.status_code, refused.json()["detail"]) == (404, "not_found"), body
    assert _records(store=store) == []


@pytest.mark.parametrize(("harness", "status"), [
    ("codex_tab", 200), ("codex_engine", 422), ("anton", 422),
])
def test_only_a_claude_code_or_codex_tab_takes_a_text_send(*, store, library_api, harness, status):
    seq = launch(db_uri=store.db_uri, harness=harness)
    if harness == "codex_tab":
        spawn(db_uri=store.db_uri, expected_seq=seq)
    response = _put(client=library_api, body=_queued())
    assert response.status_code == status, response.text
    if status == 422:
        assert response.json() == {"detail": "harness_not_supported"}
        assert response.headers[ERROR_CODE_HEADER] == "harness_not_supported"
        assert _records(store=store) == []
    else:
        # The tab has no Agents row yet, so its state takes no text.
        assert (response.json()["harness"], response.json()["delivered"]) == (harness, "queued")
        assert _record(store=store).harness == harness


def test_a_write_that_names_another_session_or_box_or_a_bad_id_is_refused(*, store, library_api, writer):
    other = "7a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
    seq = launch(db_uri=store.db_uri, session_id=other)
    spawn(db_uri=store.db_uri, session_id=other, expected_seq=seq)
    _put(client=library_api, body=_queued())
    for body, record_id in (
        (_queued(session_id=other), RECORD),
        (_queued(box="dock"), RECORD),
        (_queued(), "rec_1"),
        (_queued(), "rec_" + "A" * 32),
        ({**_queued(), "extra": 1}, OTHER_RECORD),
        (_queued(text=""), OTHER_RECORD),
    ):
        refused = _put(client=library_api, body=body, record_id=record_id)
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"}), (body, record_id)
        assert refused.headers[ERROR_CODE_HEADER] == "invalid_argument"
    assert _records(store=store) == [RECORD]
    assert (_record(store=store).session_id, _record(store=store).box) == (WRITER, "chat_view")


def _typed_writer(*, store) -> object:
    """The writer's hooks reach the sidecar, its first turn ended, and it is idle; its hook capability."""
    seq = ready_writer(db_uri=store.db_uri)
    capability = hook_capability(db_uri=store.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Saved it.")
    set_state(db_uri=store.db_uri, state="idle")
    return capability


def _spans(*, store, prompt_id: str) -> list[tuple[str, int, int]]:
    with read_transaction(db_uri=store.db_uri) as session:
        started = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == prompt_id,
        )).one()
    return [(span["origin"], span["start"], span["end"]) for span in started.data["spans"]]


@pytest.mark.parametrize("box", ["chat_view", "dock"])
@pytest.mark.parametrize("draft", ["", "Also check the CI logs. "], ids=["alone", "after-a-draft"])
def test_the_prompt_that_carries_a_written_text_marks_it_typed(*, store, library_api, draft, box):
    capability = _typed_writer(store=store)
    _put(client=library_api, body=_queued(box=box))
    entered = datetime.now(UTC)
    _put(client=library_api, body=_written(entered_at=entered, box=box))
    hook(capability=capability, kind="UserPromptSubmit", prompt=draft + TEXT, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _spans(store=store, prompt_id="p-1") == [("typed", len(draft), len(draft) + len(TEXT))]
    assert _record(store=store).typed_at == entered + timedelta(seconds=1)


@pytest.mark.parametrize("prompt", [TEXT + " please", TEXT.upper(), "Run the flaky login test again"])
def test_a_prompt_that_does_not_end_with_the_text_marks_nothing(*, store, library_api, prompt):
    capability = _typed_writer(store=store)
    _put(client=library_api, body=_queued())
    entered = datetime.now(UTC)
    _put(client=library_api, body=_written(entered_at=entered))
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _spans(store=store, prompt_id="p-1") == []
    assert _record(store=store).typed_at is None


def test_each_record_marks_one_turn_and_only_within_the_sending_timeout(*, store, library_api):
    capability = _typed_writer(store=store)
    entered = datetime.now(UTC) - timedelta(seconds=200)
    for record_id in (RECORD, OTHER_RECORD):
        _put(client=library_api, body=_queued(), record_id=record_id)
        _put(client=library_api, body=_written(entered_at=entered), record_id=record_id)
    # Past the sending timeout of the Enter, the prompt is no longer the record's.
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1",
         received_at=entered + timedelta(seconds=121))
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=entered + timedelta(seconds=122))
    assert _spans(store=store, prompt_id="p-1") == []
    later = datetime.now(UTC) - timedelta(seconds=10)
    third = "rec_" + "2" * 32
    _put(client=library_api, body=_queued(), record_id=third)
    _put(client=library_api, body=_written(entered_at=later), record_id=third)
    for index, prompt_id in enumerate(("p-2", "p-3")):
        hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id=prompt_id,
             received_at=later + timedelta(seconds=1 + 2 * index))
        hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id=prompt_id,
             received_at=later + timedelta(seconds=2 + 2 * index))
    assert _spans(store=store, prompt_id="p-2") == [("typed", 0, len(TEXT))]
    assert _spans(store=store, prompt_id="p-3") == []
    assert [_record(store=store, record_id=record_id).typed_at is not None
            for record_id in (RECORD, OTHER_RECORD, third)] == [False, False, True]


def test_a_prompt_whose_hook_lands_before_the_written_write_still_marks_the_record(*, store, library_api):
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    hooked = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1", received_at=hooked)
    assert _spans(store=store, prompt_id="p-1") == [("typed", 0, len(TEXT))]
    _put(client=library_api, body=_written(entered_at=hooked - timedelta(milliseconds=50)))
    stored = _record(store=store)
    assert (stored.state, stored.typed_at, stored.text_sha256) == ("written", hooked, _sha256(text=TEXT))


def test_a_held_queued_record_marks_no_prompt(*, store, library_api):
    """A record the writer's state holds typed nothing, so a prompt with its words is the user's own."""
    capability = _typed_writer(store=store)
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1")
    assert _spans(store=store, prompt_id="p-1") == []


def _redirects(*, store) -> list[str]:
    return [
        intervention.source for intervention in read_interventions(db_uri=store.db_uri, session_id=WRITER)
        if intervention.kind == "redirect"
    ]


def _redirect_turns(*, store) -> list[int | None]:
    return [
        intervention.turn_index for intervention in read_interventions(db_uri=store.db_uri, session_id=WRITER)
        if intervention.kind == "redirect"
    ]


def _turn_index(*, store, prompt_id: str) -> int:
    with read_transaction(db_uri=store.db_uri) as session:
        started = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == prompt_id,
        )).one()
    return started.data["turn_index"]


@pytest.mark.parametrize("box", ["chat_view", "dock"])
@pytest.mark.parametrize("send_now", [True, False])
def test_send_now_counts_one_redirect_on_the_records_first_written_write(*, store, library_api, send_now, box):
    seq = recorded_writer(db_uri=store.db_uri)
    capability = hook_capability(db_uri=store.db_uri, seq=seq)
    start = datetime.now(UTC) - timedelta(seconds=30)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    set_state(db_uri=store.db_uri, state="working")
    assert _put(client=library_api, body=_queued(send_now=send_now, box=box)).json()["writer_state"] == "working"
    body = _written(entered_at=start + timedelta(seconds=10), send_now=send_now, box=box)
    assert _put(client=library_api, body=body).status_code == 200
    assert _put(client=library_api, body=body).status_code == 200
    assert _redirects(store=store) == (["window"] if send_now else [])


@pytest.mark.parametrize("box", ["chat_view", "dock"])
def test_send_now_counts_one_redirect_on_a_writer_whose_last_turn_ended(*, store, library_api, box):
    """WaitingOutside: the writer's turn ended and it waits for the user.
    A Send now still counts, on that ended turn."""
    seq = recorded_writer(db_uri=store.db_uri)
    capability = hook_capability(db_uri=store.db_uri, seq=seq)
    start = datetime.now(UTC) - timedelta(seconds=30)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    set_state(db_uri=store.db_uri, state="idle")
    assert _put(client=library_api, body=_queued(send_now=True, box=box)).json()["delivered"] == "to_type"
    body = _written(entered_at=start + timedelta(seconds=10), send_now=True, box=box)
    assert _put(client=library_api, body=body).status_code == 200
    # The same final write again counts nothing more.
    assert _put(client=library_api, body=body).status_code == 200
    assert _redirect_turns(store=store) == [_turn_index(store=store, prompt_id="p-1")]
    assert _redirects(store=store) == ["window"]


def test_the_start_read_lists_the_owners_queued_tray_sends_and_records(*, store, library_api, writer):
    page_id = write(db_uri=store.db_uri).page_id
    set_state(db_uri=store.db_uri, state="needs_you")
    note = add_note(client=library_api, page_id=page_id)
    queued_send = send(client=library_api, page_id=page_id, notes=[note]).json()
    assert queued_send["delivered"] == "queued"
    _put(client=library_api, body=_queued())
    _put(client=library_api, body=_queued(text="Second words.", box="dock"), record_id=OTHER_RECORD)
    removed = _put(client=library_api, body=_closed(state="removed", reason="removed_by_user", box="dock"),
                   record_id=OTHER_RECORD)
    assert removed.json()["record"]["state"] == "removed"

    read = library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=WINDOW)
    assert read.status_code == 200, read.text
    body = read.json()
    assert [(row["send_id"], row["state"], [listed["note_id"] for listed in row["notes"]]) for row in body["tray"]] == [
        (queued_send["send_id"], "queued", [note["note_id"]]),
    ]
    assert [(row["record_id"], row["state"], row["text"], row["reason"]) for row in body["records"]] == [
        (RECORD, "queued", TEXT, "needs_you"),
    ]


def _delete(*, store, operation: str, session_id: str = WRITER) -> None:
    """The row's Delete records of a Stopped writer, whose launch stays open, or Settings' Delete all."""
    if operation == "all":
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    else:
        set_state(db_uri=store.db_uri, state="stopped", session_id=session_id)
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id=session_id)


def _end_agent(*, store, session_id: str = WRITER) -> None:
    """End agent, as the launcher stores it: the launch closes and the row ends."""
    append_event(db_uri=store.db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, session_id=session_id, work_item_id="wi_12", harness="claude_code",
        source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))


@pytest.mark.parametrize("operation", ["all", "row"])
def test_a_records_delete_of_a_live_agent_closes_its_queued_records_without_their_text(
    *, store, library_api, writer, operation,
):
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    _put(client=library_api, body=_queued(), record_id=OTHER_RECORD)
    _put(client=library_api, body=_written(), record_id=OTHER_RECORD)
    removed = "rec_" + "2" * 32
    _put(client=library_api, body=_queued(), record_id=removed)
    _put(client=library_api, body=_closed(state="removed", reason="removed_by_user"), record_id=removed)
    _delete(store=store, operation=operation)
    assert _records(store=store) == [RECORD]
    closed = _record(store=store)
    assert (closed.state, closed.reason, closed.text, closed.text_sha256, closed.text_length, closed.writer_state,
            closed.typed_at) == ("removed", None, None, None, None, None, None)
    assert (closed.owner_user_id, closed.session_id, closed.launch_seq) == (OWNER, WRITER, writer)
    assert closed.records_deleted_at is not None
    # Desktop main drops the item at its next write, whatever the write, rather than type the text.
    for body in (_queued(), _queued(send_now=True), _written(), _closed(state="tab_gone"),
                 _closed(state="removed", reason="removed_by_user")):
        refused = _put(client=library_api, body=body)
        assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_closed"}), body
        assert refused.headers[ERROR_CODE_HEADER] == "send_record_closed"
    assert _record(store=store).model_dump() == closed.model_dump()
    assert _redirects(store=store) == []
    assert library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=WINDOW).json()["records"] == []
    # A later delete keeps it while the launch is open.
    _delete(store=store, operation=operation)
    assert _records(store=store) == [RECORD]


def test_a_record_a_records_delete_closed_marks_no_prompt(*, store, library_api):
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1")
    assert _spans(store=store, prompt_id="p-1") == []
    assert _record(store=store).typed_at is None


@pytest.mark.parametrize("operation", ["all", "row"])
def test_a_records_delete_of_an_agent_with_no_open_launch_deletes_every_record(
    *, store, library_api, writer, operation,
):
    _put(client=library_api, body=_queued())
    # The record an earlier delete closed while the launch was open goes too.
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    _put(client=library_api, body=_queued(), record_id=OTHER_RECORD)
    assert _records(store=store) == [RECORD, OTHER_RECORD]
    _end_agent(store=store)
    _delete(store=store, operation=operation)
    assert _records(store=store) == []
    refused = _put(client=library_api, body=_queued())
    assert (refused.status_code, refused.json()) == (404, {"detail": "not_found"})


def test_delete_all_closes_or_deletes_each_agents_records_by_its_own_launch(*, store, library_api, writer):
    ended = "7a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
    seq = launch(db_uri=store.db_uri, session_id=ended)
    spawn(db_uri=store.db_uri, session_id=ended, expected_seq=seq)
    set_state(db_uri=store.db_uri, state="idle", session_id=ended)
    _put(client=library_api, body=_queued())
    _put(client=library_api, body=_queued(session_id=ended), record_id=OTHER_RECORD)
    _end_agent(store=store, session_id=ended)
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert _records(store=store) == [RECORD]
    assert (_record(store=store).state, _record(store=store).text) == ("removed", None)
