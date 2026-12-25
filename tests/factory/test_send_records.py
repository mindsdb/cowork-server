"""Text sends: desktop main's record of the user's text from Chat or the
coordinator's panel, the writer's answer to each write, the typed mark on
the prompt that carried the text, the Send now redirect, the start read and
the records delete."""

import ast
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof
from cowork.factory import events, send_records
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_QUEUED_SENDS_PATH,
    FACTORY_SEND_RECORD_PATH,
    FACTORY_SEND_RECORD_TAKEN_PATH,
    FACTORY_SEND_RECORDS_PATH,
    FACTORY_SIGNED_IN_HEADER,
)
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, FactorySendRecordRow, FactorySessionRow, MailMessage
from cowork.factory.notifier import notifier_for
from cowork.factory.records import read_interventions
from cowork.factory.records_delete import delete_agent_records, delete_all_records
from cowork.factory.send_records import record_key
from cowork.factory.tray_checks import settle_due_sends
from cowork.factory.tray_message import submitted_positions
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    WRITER_NAME,
    add_note,
    exit_before_any_hook,
    exit_writer,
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
#: Ids desktop main couldn't have made, ``rec_`` and 32 lowercase hex digits.
_NOT_RECORD_IDS = (
    "rec_1", "rec_" + "A" * 32, "rec_0x" + "0" * 30, "rec_" + "0" * 31 + " ", "REC_" + "0" * 32, "0" * 32,
)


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


def _held_message(*, db_uri, mail_id, created_at=None):
    from cowork.factory.mail_wake import refresh_mail

    with write_transaction(db_uri=db_uri) as db:
        row = db.get(FactorySessionRow, WRITER)
        row.projection = {**row.projection, "mail_holds": {**row.projection.get("mail_holds", {}), mail_id: "permission_class"}}
        db.add(MailMessage(id=mail_id, user_id=OWNER, project_id=PROJECT, from_session="review",
                           to_session=WRITER, kind="mail", subject="review", body="ready", created_at=created_at or datetime.now(UTC)))
        db.flush()
        refresh_mail(session=db, session_id=WRITER, user_id=OWNER, project_id=PROJECT)
        return row.projection["mail_batch_id"]


def test_mail_delivery_accepts_only_the_fixed_text_and_returns_no_draft_when_removed(*, store, library_api, writer):
    fixed = "Read your new messages with mail_read."
    assert _put(client=library_api, body=_queued(text="sender's subject", box="mail_delivery")).status_code == 422
    set_state(db_uri=store.db_uri, state="needs_you")
    batch = _held_message(db_uri=store.db_uri, mail_id="held")
    body = _queued(text=fixed, box="mail_delivery", mail_batch_id=batch)
    held = _put(client=library_api, body=body)
    assert _put(client=library_api, body=body, record_id=OTHER_RECORD).status_code == 409
    assert held.json()["delivered"] == "queued", held.text
    removed = _put(client=library_api, body=_closed(state="removed", reason="removed_by_user", box="mail_delivery"))
    assert removed.json()["record"]["text"] is None, removed.text
    assert _put(client=library_api, body=body, record_id=OTHER_RECORD).json()["delivered"] == "queued"


def test_written_mail_delivery_clears_only_earlier_holds_and_refreshes_the_window(store, library_api, writer, monkeypatch):
    batch = _held_message(db_uri=store.db_uri, mail_id="before-click")
    body = _queued(text="Read your new messages with mail_read.", box="mail_delivery", mail_batch_id=batch)
    assert _put(client=library_api, body=body).json()["delivered"] == "to_type"
    claimed = _record(store=store)
    assert claimed.mail_ids == ["before-click"]
    _held_message(db_uri=store.db_uri, mail_id="after-click", created_at=claimed.created_at - timedelta(days=1))
    observed = []

    def on_refresh():
        with read_transaction(db_uri=store.db_uri) as db:
            observed.append(db.get(FactorySessionRow, WRITER).projection["mail_holds"])
            first = db.get(MailMessage, "before-click")
            assert first.manually_delivered_at is not None and first.read_at is None and first.announced_at is None
            assert db.get(MailMessage, "after-click").manually_delivered_at is None

    monkeypatch.setattr(notifier_for(db_uri=store.db_uri), "publish_state_change", on_refresh)
    answer = _put(client=library_api, body=_written(box="mail_delivery"))
    assert answer.status_code == 200, answer.text
    assert observed == [{"after-click": "permission_class"}]
    assert _put(client=library_api, body=body, record_id=OTHER_RECORD).status_code == 409
    with read_transaction(db_uri=store.db_uri) as db:
        new_batch = db.get(FactorySessionRow, WRITER).projection["mail_batch_id"]
    assert _put(client=library_api, body={**body, "mail_batch_id": new_batch}, record_id=OTHER_RECORD).status_code == 200


def test_a_written_mail_delivery_gets_no_after_send_states_and_no_list_row(store, library_api, writer):
    # A mail delivery is a fixed nudge, not a message that wants an answer.
    batch = _held_message(db_uri=store.db_uri, mail_id="nudge")
    body = _queued(text="Read your new messages with mail_read.", box="mail_delivery", mail_batch_id=batch)
    assert _put(client=library_api, body=body).status_code == 200
    assert _record(store=store).check_due_at is None
    assert _put(client=library_api, body=_written(box="mail_delivery")).status_code == 200
    written = _record(store=store)
    assert (written.state, written.text, written.check_due_at) == ("written", None, None)
    assert settle_due_sends(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(hours=1)) == 0
    assert _record(store=store).state == "written"
    listed = library_api.get(FACTORY_SEND_RECORDS_PATH, params={"session_id": WRITER})
    assert (listed.status_code, listed.json()) == (200, {"records": []})
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "send_record.changed")).all() == []


def test_recovered_mail_delivery_and_repeated_completion_acknowledge_only_the_original_batch(store, library_api, writer):
    batch = _held_message(db_uri=store.db_uri, mail_id="first")
    body = _queued(text="Read your new messages with mail_read.", box="mail_delivery", mail_batch_id=batch)
    assert _put(client=library_api, body=body).status_code == 200
    _held_message(db_uri=store.db_uri, mail_id="second", created_at=_record(store=store).created_at - timedelta(days=1))
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactorySendRecordRow, RECORD).typed_at = datetime.now(UTC)
    result = send_records.queued_sends(db_uri=store.db_uri, owner_user_id=OWNER)
    assert result.records == [] and _record(store=store).state == "written"
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, WRITER)
        assert row.projection["mail_holds"] == {"second": "permission_class"}
        assert row.projection.get("mail_delivered_through") is None
        first = db.get(MailMessage, "first")
        assert first.manually_delivered_at == db.get(FactorySendRecordRow, RECORD).written_at
        assert first.read_at is None and first.announced_at is None
        assert db.get(MailMessage, "second").manually_delivered_at is None
    assert _put(client=library_api, body=_written(box="mail_delivery")).status_code == 200
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactorySessionRow, WRITER).projection["mail_holds"] == {"second": "permission_class"}
        assert db.get(MailMessage, "second").manually_delivered_at is None


def test_recovery_of_a_pre_upgrade_mail_send_without_claimed_ids_uses_its_original_timestamp(store, library_api, writer):
    batch = _held_message(db_uri=store.db_uri, mail_id="first")
    body = _queued(text="Read your new messages with mail_read.", box="mail_delivery", mail_batch_id=batch)
    assert _put(client=library_api, body=body).status_code == 200
    record = _record(store=store)
    _held_message(db_uri=store.db_uri, mail_id="second", created_at=record.created_at + timedelta(seconds=1))
    with write_transaction(db_uri=store.db_uri) as db:
        legacy = db.get(FactorySendRecordRow, RECORD)
        legacy.mail_ids = None
        legacy.typed_at = datetime.now(UTC)
    assert send_records.queued_sends(db_uri=store.db_uri, owner_user_id=OWNER).records == []
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, WRITER)
        assert row.projection["mail_holds"] == {"second": "permission_class"}
        # A record already recovered by an older version may lack the acknowledgement too.
        row.projection = {**row.projection, "mail_delivered_through": None}
    assert _put(client=library_api, body=_written(box="mail_delivery")).status_code == 200
    with read_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, WRITER)
        assert datetime.fromisoformat(row.projection["mail_delivered_through"]) == record.created_at
        assert row.projection["mail_holds"] == {"second": "permission_class"}
        assert db.get(MailMessage, "first").manually_delivered_at is None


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


@pytest.mark.parametrize(("screen_session", "idle_under_ask", "delivered", "writer_state", "reason"), [
    (WRITER, True, "to_type", "idle", None),
    # The turn still runs under the ask, so the text joins it as its next step.
    (WRITER, False, "to_type", "working", None),
    # A clear box read of another session's tab changes nothing.
    ("someone-else", True, "queued", None, "needs_you"),
])
def test_a_queued_write_whose_writers_screen_reads_a_clear_box_types_into_a_needs_you_writer(
    *, store, library_api, writer, screen_session, idle_under_ask, delivered, writer_state, reason,
):
    set_state(db_uri=store.db_uri, state="needs_you", blocking=True)
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, WRITER)
        row.projection = {**row.projection, "idle_under_ask": idle_under_ask}
        db.add(row)
    answer = _put(client=library_api, body=_queued(
        screen={"session_id": screen_session, "turn": None, "box": "clear"},
    )).json()
    assert (answer["delivered"], answer["writer_state"], answer["record"]["reason"]) == (
        delivered, writer_state, reason,
    )
    # The record keeps the answer's writer state, from which its typing's submit check starts.
    assert _record(store=store).writer_state == writer_state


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
    """Exit 0 is the agent's end. The closed record keeps the words until a box takes them back."""
    exit_writer(db_uri=store.db_uri, seq=writer, exit_code=0)
    answer = _put(client=library_api, body=_queued()).json()
    assert (answer["delivered"], answer["record"]["state"], answer["record"]["text"]) == (None, "tab_gone", TEXT)
    assert _record(store=store).text == TEXT
    # The same final state again answers the record as it stands; any other write is refused.
    again = _put(client=library_api, body=_closed(state="tab_gone"))
    assert (again.status_code, again.json()["record"]["state"]) == (200, "tab_gone")
    refused = _put(client=library_api, body=_queued())
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_closed"})
    assert refused.headers[ERROR_CODE_HEADER] == "send_record_closed"


@pytest.mark.parametrize("exit_code", [1, None])
def test_a_queued_write_after_an_exit_resume_can_continue_waits_for_the_resume(
    *, store, library_api, writer, exit_code,
):
    """The writer's process ended alone with a code other than 0, or none, so
    it is Failed with Resume offered: the text waits, Send now or not."""
    exit_writer(db_uri=store.db_uri, seq=writer, exit_code=exit_code)
    for send_now in (False, True):
        answer = _put(client=library_api, body=_queued(send_now=send_now)).json()
        assert (answer["delivered"], answer["record"]["state"], answer["record"]["reason"]) == (
            "queued", "queued", "stopped",
        )
    assert _record(store=store).text == TEXT


def test_a_queued_write_after_an_exit_before_any_hook_closes_the_record(*, store, library_api):
    """The writer's row is Failed with Open terminal, not Resume, so the
    text comes back rather than wait for a Resume nobody offers."""
    spawn(db_uri=store.db_uri, expected_seq=launch(db_uri=store.db_uri))
    exit_before_any_hook(db_uri=store.db_uri)
    answer = _put(client=library_api, body=_queued()).json()
    assert (answer["delivered"], answer["record"]["state"], answer["record"]["text"]) == (None, "tab_gone", TEXT)


def test_a_written_write_keeps_the_text_beside_its_digest_and_answers_a_repeat_as_it_stands(
    *, store, library_api, writer,
):
    """The text stays for the user's Retry or Ask again until the record is answered or resolved."""
    _put(client=library_api, body=_queued())
    entered = datetime.now(UTC) - timedelta(seconds=1)
    response = _put(client=library_api, body=_written(entered_at=entered))
    assert response.status_code == 200, response.text
    record = response.json()["record"]
    assert (record["state"], record["text"], record["reason"]) == ("written", TEXT, None)
    assert datetime.fromisoformat(record["written_at"]) == entered
    assert response.json()["delivered"] is None
    stored = _record(store=store)
    assert (stored.text, stored.text_sha256, stored.text_length, stored.writer_state) == (
        TEXT, _sha256(text=TEXT), len(TEXT), "idle",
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
def test_removed_closes_a_queued_record_and_keeps_its_text_for_a_box(*, store, library_api, writer, reason):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    removed = _put(client=library_api, body=_closed(state="removed", reason=reason)).json()["record"]
    assert (removed["state"], removed["reason"], removed["text"], removed["taken_at"]) == (
        "removed", reason, TEXT, None,
    )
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


def test_tab_gone_closes_a_queued_record_and_keeps_its_text_for_a_box(*, store, library_api, writer):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    gone = _put(client=library_api, body=_closed(state="tab_gone")).json()["record"]
    assert (gone["state"], gone["reason"], gone["text"]) == ("tab_gone", None, TEXT)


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
        # The start read writes too, so where no hand-off is held it is refused as the writes are.
        read = library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=headers)
        assert (read.status_code, read.json()) == (403, {"detail": WindowProof.REFUSAL})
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
        ({**_queued(), "extra": 1}, OTHER_RECORD),
        (_queued(text=""), OTHER_RECORD),
    ):
        refused = _put(client=library_api, body=body, record_id=record_id)
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"}), (body, record_id)
        assert refused.headers[ERROR_CODE_HEADER] == "invalid_argument"
    # The route reads a record only by the id rebuilt from its number, so any other id is no record's.
    for record_id in _NOT_RECORD_IDS:
        refused = _put(client=library_api, body=_queued(), record_id=record_id)
        assert (refused.status_code, refused.json()) == (404, {"detail": "not_found"}), record_id
        assert refused.headers[ERROR_CODE_HEADER] == "not_found"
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
    # The written write keeps the mark, and the marked prompt reads the record.
    assert (stored.state, stored.typed_at, stored.read_at, stored.text_sha256) == (
        "read", hooked, hooked, _sha256(text=TEXT),
    )


def test_a_mail_delivery_whose_prompt_lands_before_its_written_write_never_reads(*, store, library_api):
    capability = _typed_writer(store=store)
    nudge = "Read your new messages with mail_read."
    batch = _held_message(db_uri=store.db_uri, mail_id="early")
    body = _queued(text=nudge, box="mail_delivery", mail_batch_id=batch)
    assert _put(client=library_api, body=body).json()["delivered"] == "to_type"
    hooked = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=nudge, prompt_id="p-1", received_at=hooked)
    _put(client=library_api, body=_written(box="mail_delivery", entered_at=hooked - timedelta(milliseconds=50)))
    hook(capability=capability, kind="Stop", last_assistant_message="", prompt_id="p-1")
    stored = _record(store=store)
    assert (stored.state, stored.read_at) == ("written", None)
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "send_record.changed")).all() == []


def _opener(*, store, prompt_id: str) -> str:
    with read_transaction(db_uri=store.db_uri) as session:
        started = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == prompt_id,
        )).one()
    return started.data["opened_by"]


#: What a user copies from the Chat: another session's message with its wrapper, or Claude Code's notice about one.
_PEER = '<cross-session-message from="uds:/tmp/a.sock" from-name="probe">\nhi there\n</cross-session-message>'
_NOTICE = "[Cross-session delivery notice] Your message was denied (recipient: uds:/tmp/a.sock; msg_id: m1)."


@pytest.mark.parametrize("written", [True, False], ids=["written", "hook-first"])
@pytest.mark.parametrize("text", [_PEER, _PEER + "\n\nWhat does this want?", _NOTICE])
@pytest.mark.parametrize("box", ["chat_view", "dock"])
def test_a_text_send_that_reads_as_another_sessions_message_opens_the_users_turn(
    *, store, library_api, box, text, written,
):
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued(text=text, box=box)).json()["delivered"] == "to_type"
    entered = datetime.now(UTC)
    if written:
        _put(client=library_api, body=_written(entered_at=entered, box=box))
    for index, prompt_id in enumerate(("p-1", "p-2")):
        hook(capability=capability, kind="UserPromptSubmit", prompt=text, prompt_id=prompt_id,
             received_at=entered + timedelta(seconds=1 + 2 * index))
        hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id=prompt_id,
             received_at=entered + timedelta(seconds=2 + 2 * index))
    assert _opener(store=store, prompt_id="p-1") == "user"
    assert _spans(store=store, prompt_id="p-1") == [("typed", 0, len(text))]
    # One send is one prompt, so the same text again is the other session's.
    assert _opener(store=store, prompt_id="p-2") == "peer_message"


@pytest.mark.parametrize("sent", [
    None, "hi there", "</cross-session-message>", _PEER.replace("hi there", "Hi there"), _PEER + " ok?",
], ids=["no-send", "other-words", "its-last-words", "one-letter-apart", "words-after-it"])
def test_another_sessions_message_is_never_the_users_text_send(*, store, library_api, sent):
    capability = _typed_writer(store=store)
    entered = datetime.now(UTC)
    if sent is not None:
        _put(client=library_api, body=_queued(text=sent))
        _put(client=library_api, body=_written(entered_at=entered))
    hook(capability=capability, kind="UserPromptSubmit", prompt=_PEER, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _opener(store=store, prompt_id="p-1") == "peer_message"


def test_a_text_send_to_an_earlier_launch_never_makes_another_sessions_message_the_users(*, store, library_api):
    capability = _typed_writer(store=store)
    entered = datetime.now(UTC)
    _put(client=library_api, body=_queued(text=_PEER))
    _put(client=library_api, body=_written(entered_at=entered))
    with write_transaction(db_uri=store.db_uri) as session:
        session.exec(select(FactorySendRecordRow)).one().launch_seq -= 1
    hook(capability=capability, kind="UserPromptSubmit", prompt=_PEER, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _opener(store=store, prompt_id="p-1") == "peer_message"


def test_a_held_queued_record_marks_no_prompt(*, store, library_api):
    """A record the writer's state holds typed nothing, so a prompt with its words is the user's own."""
    capability = _typed_writer(store=store)
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1")
    assert _spans(store=store, prompt_id="p-1") == []


@pytest.mark.parametrize(("text", "prompt", "typed"), [
    # Desktop main's typing drops a tab.
    ("Run:\tmake test", "Run:make test", "Run:make test"),
    # Claude Code drops a soft hyphen and a zero-width space at submit.
    ("re\u00adtry the zero\u200bwidth case", "retry the zerowidth case", "retry the zerowidth case"),
    # Desktop main types a space after a closing picker token.
    ("look at @src/app.ts", "look at @src/app.ts ", "look at @src/app.ts"),
    # A line break comes as a line feed.
    ("first\r\nsecond", "first\nsecond", "first\nsecond"),
    # The prompt keeps a character Claude Code drops inside the text, and the span still covers it.
    ("one two", "one\u200b two", "one\u200b two"),
    # Desktop main's typing drops VT, FF and NEL, which Claude Code would turn into a line feed.
    ("line one\x0bline two", "line oneline two", "line oneline two"),
    ("line one\x0cline two", "line oneline two", "line oneline two"),
    ("line one\x85line two", "line oneline two", "line oneline two"),
], ids=["tab", "hidden", "picker-space", "crlf", "kept-in-prompt", "vt", "ff", "nel"])
def test_the_typed_mark_compares_the_text_as_typed_and_submitted(*, store, library_api, text, prompt, typed):
    capability = _typed_writer(store=store)
    draft = "Also check the CI logs. "
    _put(client=library_api, body=_queued(text=text))
    entered = datetime.now(UTC)
    _put(client=library_api, body=_written(entered_at=entered))
    hook(capability=capability, kind="UserPromptSubmit", prompt=draft + prompt, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    [(origin, start, end)] = _spans(store=store, prompt_id="p-1")
    assert (origin, (draft + prompt)[start:end]) == ("typed", typed)
    assert _record(store=store).typed_at is not None


def test_a_queued_record_the_hook_found_first_compares_as_typed_too(*, store, library_api):
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued(text="Run:\tmake test")).json()["delivered"] == "to_type"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run:make test", prompt_id="p-1")
    assert _spans(store=store, prompt_id="p-1") == [("typed", 0, len("Run:make test"))]


def test_a_prompt_no_record_could_mark_skips_the_comparison(*, store, library_api, monkeypatch):
    """Every prompt's start reads the session's text records, and only a
    candidate record makes the prompt pay for its comparison form."""
    capability = _typed_writer(store=store)
    compared: list[str] = []

    def counted(*, text: str) -> tuple[str, list[int]]:
        compared.append(text)
        return submitted_positions(text=text)

    monkeypatch.setattr(send_records, "submitted_positions", counted)
    hook(capability=capability, kind="UserPromptSubmit", prompt="A long pasted prompt. " * 500, prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert compared == []
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-2")
    assert compared == [TEXT]
    assert _spans(store=store, prompt_id="p-2") == [("typed", 0, len(TEXT))]


def test_send_records_imports_no_private_name_of_another_module():
    """A private helper's contract changes with its own module alone, so
    send records read only the public names of the modules they share."""
    tree = ast.parse(Path(send_records.__file__).read_text(encoding="utf-8"))
    private = [
        f"{node.module}.{alias.name}" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        for alias in node.names if alias.name.startswith("_")
    ]
    assert private == []


def test_the_longest_matching_text_takes_the_mark_before_an_older_shorter_one(*, store, library_api):
    """An older record whose text ends the newer one's never takes the newer prompt's mark."""
    capability = _typed_writer(store=store)
    entered = datetime.now(UTC) - timedelta(seconds=20)
    for record_id, text, at in ((RECORD, "run the tests", entered), (OTHER_RECORD, "please run the tests",
                                                                      entered + timedelta(seconds=5))):
        _put(client=library_api, body=_queued(text=text), record_id=record_id)
        _put(client=library_api, body=_written(entered_at=at), record_id=record_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt="please run the tests", prompt_id="p-1",
         received_at=entered + timedelta(seconds=6))
    assert _spans(store=store, prompt_id="p-1") == [("typed", 0, len("please run the tests"))]
    assert [_record(store=store, record_id=record_id).typed_at is not None for record_id in (RECORD, OTHER_RECORD)] == [
        False, True,
    ]


def test_a_written_record_takes_the_mark_before_an_older_queued_one_with_the_same_text(*, store, library_api):
    """Of two sends with the same words, the one Cowork entered takes the prompt's mark. The other stays
    unmarked, so the start read never closes it as written and its words still come back."""
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued(), record_id=RECORD).json()["delivered"] == "to_type"
    entered = datetime.now(UTC) + timedelta(seconds=1)
    _put(client=library_api, body=_queued(), record_id=OTHER_RECORD)
    _put(client=library_api, body=_written(entered_at=entered), record_id=OTHER_RECORD)
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _spans(store=store, prompt_id="p-1") == [("typed", 0, len(TEXT))]
    assert [_record(store=store, record_id=record_id).typed_at is not None for record_id in (RECORD, OTHER_RECORD)] == [
        False, True,
    ]
    assert _record(store=store, record_id=RECORD).state == "queued"


def test_a_trust_dialog_the_agent_list_found_holds_a_text_send_now(*, store, library_api):
    """The agent list alone opens the trust state, below full watch, and
    Cowork never types into its dialog."""
    seq = launch(db_uri=store.db_uri)
    spawn(db_uri=store.db_uri, expected_seq=seq)
    append_event(db_uri=store.db_uri, event=events.SessionTrustPending(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="agent_view",
    ))
    for send_now in (False, True):
        answer = _put(client=library_api, body=_queued(send_now=send_now)).json()
        assert (answer["delivered"], answer["record"]["reason"]) == ("queued", "needs_you"), send_now


def test_each_written_record_id_is_its_own_key():
    for _ in range(50):
        record_id = f"rec_{uuid4().hex}"
        assert record_key(record_id) == record_id
    for record_id in (*_NOT_RECORD_IDS, "rec_1/../rec_2"):
        assert record_key(record_id) is None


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

    read = library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=MAIN)
    assert read.status_code == 200, read.text
    body = read.json()
    assert [(row["send_id"], row["state"], [listed["note_id"] for listed in row["notes"]]) for row in body["tray"]] == [
        (queued_send["send_id"], "queued", [note["note_id"]]),
    ]
    assert [(row["record_id"], row["state"], row["text"], row["reason"]) for row in body["records"]] == [
        (RECORD, "queued", TEXT, "needs_you"),
    ]
    # The record the user removed keeps its words until a box takes them back.
    assert [(row["record_id"], row["state"], row["text"], row["reason"]) for row in body["returned"]] == [
        (OTHER_RECORD, "removed", "Second words.", "removed_by_user"),
    ]


def _take(*, client, record_id: str = RECORD, headers=MAIN):
    return client.post(FACTORY_SEND_RECORD_TAKEN_PATH.replace("{record_id}", record_id), headers=headers)


def _start_read(*, client) -> dict:
    read = client.get(FACTORY_QUEUED_SENDS_PATH, headers=MAIN)
    assert read.status_code == 200, read.text
    return read.json()


@pytest.mark.parametrize(("state", "reason"), [
    ("tab_gone", None), ("removed", "switched_accounts"), ("removed", "restarted"), ("removed", "removed_by_user"),
])
def test_a_closed_records_words_come_back_at_every_start_read_until_a_box_takes_them(
    *, store, library_api, writer, state, reason,
):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued(box="dock"))
    _put(client=library_api, body=_closed(state=state, reason=reason, box="dock"))
    # Each start read, as after a quit before any box took them, returns the words again.
    for _ in range(2):
        body = _start_read(client=library_api)
        assert body["records"] == []
        assert [(row["record_id"], row["box"], row["state"], row["reason"], row["text"], row["taken_at"])
                for row in body["returned"]] == [(RECORD, "dock", state, reason, TEXT, None)]

    taken = _take(client=library_api)
    assert taken.status_code == 200, taken.text
    row = taken.json()
    assert (row["record_id"], row["state"], row["reason"], row["text"]) == (RECORD, state, reason, None)
    taken_at = datetime.fromisoformat(row["taken_at"])
    assert taken_at > datetime.now(UTC) - timedelta(seconds=5)
    assert _record(store=store).text is None
    assert _start_read(client=library_api)["returned"] == []
    # A take again, as desktop main retries one whose answer it lost, answers the record as it stands.
    again = _take(client=library_api)
    assert (again.status_code, again.json()) == (200, row)


def test_the_take_refuses_a_queued_record_and_one_that_is_no_records(*, store, library_api, writer):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    queued = _take(client=library_api)
    assert (queued.status_code, queued.json()) == (409, {"detail": "send_record_queued"})
    assert queued.headers[ERROR_CODE_HEADER] == "send_record_queued"
    assert _record(store=store).text == TEXT
    for record_id in (OTHER_RECORD, *_NOT_RECORD_IDS):
        missing = _take(client=library_api, record_id=record_id)
        assert (missing.status_code, missing.json()) == (404, {"detail": "not_found"}), record_id
        assert missing.headers[ERROR_CODE_HEADER] == "not_found"
    # Another owner's record is no record of this owner's.
    _put(client=library_api, body=_closed(state="tab_gone"))
    with write_transaction(db_uri=store.db_uri) as session:
        stored = session.get(FactorySendRecordRow, RECORD)
        stored.owner_user_id = "someone-else"
        session.add(stored)
    elsewhere = _take(client=library_api)
    assert (elsewhere.status_code, elsewhere.json()) == (404, {"detail": "not_found"})


def test_the_take_needs_the_window_proof_and_the_launch_app_secret(*, store, library_api, writer):
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    _put(client=library_api, body=_closed(state="tab_gone"))
    without_proof = {key: value for key, value in MAIN.items() if key != app_secret.WINDOW_PROOF_HEADER}
    refused = _take(client=library_api, headers=without_proof)
    assert (refused.status_code, refused.json()) == (403, {"detail": WindowProof.REFUSAL})
    refused = _take(client=library_api, headers=WINDOW)
    assert (refused.status_code, refused.json()) == (403, {"detail": "app_secret_required"})
    assert (_record(store=store).text, _record(store=store).taken_at) == (TEXT, None)


@pytest.mark.parametrize("refusal", ["no-app-secret", "no-assertion", "wrong-assertion", "tenant-scope"])
def test_the_start_read_takes_the_guards_of_a_write_and_a_refused_read_closes_nothing(
    *, store, library_api, monkeypatch, refusal,
):
    """The start read closes each record a prompt took as typed, so only
    desktop main, signed in and under no tenant scope, may make it."""
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1")
    headers = dict(WINDOW) if refusal == "no-app-secret" else dict(MAIN)
    if refusal == "no-assertion":
        del headers[FACTORY_SIGNED_IN_HEADER]
    elif refusal == "wrong-assertion":
        headers[FACTORY_SIGNED_IN_HEADER] = "0"
    elif refusal == "tenant-scope":
        monkeypatch.setattr("cowork.factory.library_routes.tenant_scope_required", lambda: True)
    refused = library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=headers)
    assert (refused.status_code, refused.json()) == {
        "no-app-secret": (403, {"detail": "app_secret_required"}),
        "no-assertion": (401, {"detail": "factory_assertion_required"}),
        "wrong-assertion": (401, {"detail": "factory_assertion_required"}),
        "tenant-scope": (401, {"detail": "signed_in_account_required"}),
    }[refusal]
    stored = _record(store=store)
    assert (stored.state, stored.text) == ("queued", TEXT)


def test_the_start_read_closes_a_queued_record_a_prompt_took_as_typed_as_written(*, store, library_api):
    """The prompt's hook marked the record before desktop main's written
    write, which never landed: the words went to the writer, so they never
    come back to a box, and the prompt read the record."""
    capability = _typed_writer(store=store)
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    hooked = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1", received_at=hooked)
    assert (_record(store=store).state, _record(store=store).typed_at) == ("queued", hooked)
    # A second record that no prompt took stays queued and is listed.
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=_queued(text="Second words."), record_id=OTHER_RECORD)

    body = _start_read(client=library_api)
    assert [row["record_id"] for row in body["records"]] == [OTHER_RECORD]
    assert body["returned"] == []
    stored = _record(store=store)
    assert (stored.state, stored.text, stored.written_at, stored.typed_at, stored.read_at, stored.writer_state) == (
        "read", TEXT, hooked, hooked, hooked, "idle",
    )
    assert (stored.text_sha256, stored.text_length) == (_sha256(text=TEXT), len(TEXT))
    # Desktop main's late written write repeats Cowork's Enter, so it answers as it stands.
    late = _put(client=library_api, body=_written(entered_at=hooked))
    assert (late.status_code, late.json()["record"]["state"]) == (200, "read")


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
    assert _start_read(client=library_api)["records"] == []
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
