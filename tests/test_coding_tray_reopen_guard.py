"""A Reopen and Send resumes a cancelled Code task for the writer's current launch. Later Library sends on
that launch may still need to start its first turn if the original delivery failed."""

from pathlib import Path
from uuid import uuid4

import pytest

from cowork.coding.contracts import SessionCreateRequest, SessionStatus
from cowork.coding.control_errors import StateConflict
from cowork.factory import engine_plan_go, engine_wrap_up, events, library, tray, tray_native
from cowork.factory.event_stream import append_event
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, LibraryTraySendRow
from cowork.factory.session_launches import launch_scope
from cowork.factory.tray_contracts import TrayNoteCreate, TrayRetry, TraySendNote, TraySendRequest
from cowork.factory.tray_reopen import record_reopen_go
from cowork.factory.write_path import read_transaction
from tests.factory.tray_setup import FIRST, OWNER, PROJECT, launch, note_body
from tests.support.waits import HANG_SECONDS
from tests.support.coding.service_fakes import (
    CREDS, FakeEngine, repository, service_with, wait_for_status, wait_for_turn_thread,
)


@pytest.fixture
def cancelled_writer(tmp_path: Path):
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Long turn"), CREDS, "fake", "fake-model",
    )
    assert engine.started.wait(timeout=HANG_SECONDS)
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)
    wait_for_turn_thread(created.id)
    engine.block_until_cancel = False

    db_uri = f"sqlite:///{tmp_path / 'factory.db'}"
    run_factory_migrations(db_uri=db_uri)
    service.factory_db_uri = db_uri
    return service, created.id, engine, db_uri


@pytest.mark.parametrize("reopening", [False, True], ids=["ordinary-launch", "reopen-launch"])
def test_a_cancelled_task_accepts_a_current_library_send_only_on_a_reopen_launch(
    cancelled_writer, monkeypatch: pytest.MonkeyPatch, reopening: bool,
) -> None:
    service, writer, _, _ = cancelled_writer
    monkeypatch.setattr(tray_native, "current_instruction", lambda **_: True)
    monkeypatch.setattr(tray_native, "factory_question_pending", lambda **_: False)
    asked: list[EngineSubmission] = []

    def reopening_send(*, db_uri: str, session_id: str, submission: EngineSubmission) -> bool:
        asked.append(submission)
        return reopening

    monkeypatch.setattr(tray_native, "reopening_send", reopening_send)
    submission = EngineSubmission(launch_seq=2, spans=[], tray_send_id="snd_" + "0" * 32, tray_instruction_id="i-1")
    if not reopening:
        with pytest.raises(StateConflict, match="Resume the stopped agent"):
            service.submit_turn(writer, "The notes", CREDS, factory_input=submission)
    else:
        service.submit_turn(writer, "The notes", CREDS, factory_input=submission)
        assert service.get_session(writer).status != SessionStatus.cancelled
    assert asked == [submission]


@pytest.mark.parametrize("blocked_by", ["unavailable", "old_terminal"])
def test_a_second_page_can_start_the_reopened_writers_turn_after_the_first_delivery_failed(
    cancelled_writer, monkeypatch: pytest.MonkeyPatch, blocked_by: str,
) -> None:
    service, writer, engine, db_uri = cancelled_writer
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: service)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: service)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDS)
    from cowork.factory.tray_reopen import PinnedReopenSkills

    monkeypatch.setattr(tray, "pin_reopen_skills", lambda **_: PinnedReopenSkills("a" * 64, None))
    first_launch = launch(db_uri=db_uri, session_id=writer, harness="codex_engine")
    first_page, second_page = [
        library.write_page(
            db_uri=db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=writer, flow_agent="build",
            harness="codex_engine", work_item_id="wi_12", kind="findings", title=title, markdown=FIRST,
        ).page_id
        for title in ("Clock test", "Clock diagnosis")
    ]
    append_event(db_uri=db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=writer, harness="codex_engine",
        source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))

    def send(page_id: str):
        note = tray.create_note(
            db_uri=db_uri, owner_user_id=OWNER, create=TrayNoteCreate.model_validate(note_body(page_id=page_id)),
        )
        request = TraySendRequest(page_id=page_id, notes=[
            TraySendNote(note_id=note.note_id, resolved_version=1, line=3, number=1),
        ])
        return tray.send_notes(db_uri=db_uri, owner_user_id=OWNER, request=request)

    first = send(first_page)
    assert first.delivered == "proposed" and first.reopen is not None
    record_reopen_go(db_uri=db_uri, owner=OWNER, ask_id=first.reopen.ask_id,
                     body={"decision": "reopen", "opened_seq": first.reopen.opened_seq})

    def unavailable(*args, **kwargs):
        raise OSError("Code unavailable")

    with monkeypatch.context() as outage:
        if blocked_by == "old_terminal":
            with read_transaction(db_uri=db_uri) as db:
                scope = launch_scope(db_uri=db_uri, launch=db.get(FactoryEventRow, first_launch))
            outage.setitem(service.runtimes._factory_scopes, writer, scope)
            outage.setattr(service.runtimes, "terminal_is_running", lambda sid: sid == writer)
        else:
            outage.setattr(service, "queue_turn", unavailable)
        with pytest.raises(tray.TrayError) as failed:
            tray.retry_send(db_uri=db_uri, owner_user_id=OWNER, send_id=first.send_id,
                            retry=TrayRetry(attempt_id="ra_" + uuid4().hex), reopen=True)
        assert failed.value.code == "engine_unavailable"
        with read_transaction(db_uri=db_uri) as db:
            returned = db.get(LibraryTraySendRow, first.send_id)
            assert (returned.state, returned.reason, returned.read_at) == ("returned", "not_delivered", None)
    assert service.get_session(writer).status == SessionStatus.cancelled

    # This send has no go of its own. The first send already reopened the writer.
    second = send(second_page)
    assert second.delivered == "started" and second.reopen is None
    wait_for_status(service, writer, SessionStatus.completed)
    assert second.send_id in engine.prompts[-1] and first.send_id not in engine.prompts[-1]
