"""A Proposed send's ended Codex · MindsHub or Anton writer reopens at the user's Send from its Chat composer.

The user's Reopen records the go, and the composer's Send (``FACTORY_TRAY_REOPEN_PATH``) uses it: the writer's new
launch moves its row out of Ended, and the send goes as a send to a running writer does, through the engine's new
turn or the window's chat queue. A writer that runs again, as after another send's reopen, takes the send as a Retry
does. Without a recorded go, and for a hosted tab's send, the Send reopens nothing.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import col, select

from cowork.coding.skill_layers import pinned_manifest
from cowork.coding.store import CodingStore
from cowork.factory import anton_launch, engine_plan_go, engine_wrap_up, events
from cowork.factory.contract import FACTORY_TRAY_REOPEN_PATH
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.event_stream import append_event
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, EngineAdapterWindow, FactoryEventRow, FactoryHostedTab, LibraryTraySendRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_native import reopening_send
from cowork.factory.tray_reopen import record_reopen_launch_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_engine_events import launch as launch_engine, task as engine_task
from tests.factory.test_engine_wrap_up import CREDENTIALS, FakeCode
from tests.factory.tray_setup import MAIN, OWNER, PROJECT, WINDOW, WRITER, add_note, launch, send, spawn, write


@pytest.fixture
def page(*, factory_home, library_api, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


@pytest.fixture
def code(monkeypatch):
    """Code's service with no turn running, as End agent left the writer's task."""
    fake = FakeCode()
    fake.turn_running = False
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    return fake


@pytest.fixture
def anton_installed(monkeypatch):
    monkeypatch.setattr(anton_launch, "installed_anton_version", lambda: "9.0.0")


def end(*, db_uri: str, harness: str) -> None:
    """End agent ends the writer."""
    append_event(db_uri=db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness=harness,
        source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))


def ended(*, db_uri: str, harness: str) -> None:
    """The writer launched, then End agent ended it."""
    launch(db_uri=db_uri, harness=harness)
    end(db_uri=db_uri, harness=harness)


def proposed(*, client, page: str, harness: str) -> dict:
    note = add_note(client=client, page_id=page)
    answer = send(client=client, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["harness"]) == ("proposed", harness)
    return answer


def give_go(*, client, db_uri: str, ask_id: str):
    with read_transaction(db_uri=db_uri) as db:
        opened_seq = db.get(AskRow, ask_id).opened_seq
    return client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=WINDOW,
                       json={"decision": "reopen", "opened_seq": opened_seq})


def composer_send(*, client, send_id: str, attempt_id: str | None = None):
    return client.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", send_id), headers=MAIN,
                       json={"attempt_id": attempt_id or "ra_" + uuid4().hex})


def launches(*, db_uri: str) -> list[FactoryEventRow]:
    with read_transaction(db_uri=db_uri) as db:
        return list(db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == WRITER, FactoryEventRow.kind == "session.launching",
        ).order_by(col(FactoryEventRow.seq))))


def stored(*, db_uri: str, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=db_uri) as db:
        return db.get(LibraryTraySendRow, send_id)


def row_state(*, db_uri: str) -> str:
    (row,) = [row for row in read_factory_state(db_uri=db_uri).sessions if row.session_id == WRITER]
    return row.state


def test_an_ended_engine_writer_reopens_at_the_composers_send_and_takes_the_notes_as_a_turn(
    *, factory_home, library_api, page, code,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    attempt_id = "ra_" + uuid4().hex
    reopened = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert reopened.status_code == 200, reopened.text
    assert reopened.json()["delivered"] == "started"

    first, reopen = launches(db_uri=db_uri)
    assert (first.data.get("relaunch"), reopen.data["relaunch"]) == (None, "reopen")
    assert row_state(db_uri=db_uri) != "done"
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, answer["reopen"]["ask_id"]).go_used_at is not None
    (turn,) = code.turns
    recipient, prompt, _, submission = turn
    delivered = stored(db_uri=db_uri, send_id=answer["send_id"])
    assert (recipient, submission.tray_send_id, submission.launch_seq) == (WRITER, answer["send_id"], reopen.seq)
    assert prompt == "".join(part["text"] for part in delivered.parts)
    assert delivered.state == "read"
    # Code lets this send alone into the task End agent cancelled.
    assert reopening_send(db_uri=db_uri, session_id=WRITER, submission=submission)
    other = EngineSubmission(launch_seq=reopen.seq, spans=[], tray_send_id="snd_" + uuid4().hex)
    assert not reopening_send(db_uri=db_uri, session_id=WRITER, submission=other)
    earlier = submission.model_copy(update={"launch_seq": first.seq})
    assert not reopening_send(db_uri=db_uri, session_id=WRITER, submission=earlier)

    # A repeated Send with the same attempt reads the dispatch, and a new one finds the send gone from Proposed.
    replay = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert (replay.status_code, replay.json()["delivered"]) == (200, "already_dispatched")
    again = composer_send(client=library_api, send_id=answer["send_id"])
    assert (again.status_code, again.json()["detail"]) == (409, "reopen_unavailable")
    assert len(code.turns) == 1 and len(launches(db_uri=db_uri)) == 2

    # A later launch that no reopen recorded, as after End agent and the user's Resume, lets no send past Code.
    end(db_uri=db_uri, harness="codex_engine")
    later = launch(db_uri=db_uri, harness="codex_engine")
    assert not reopening_send(db_uri=db_uri, session_id=WRITER,
                              submission=submission.model_copy(update={"launch_seq": later}))


@pytest.mark.parametrize("harness", ["codex_engine", "anton"])
def test_a_native_reopen_pins_the_skills_end_removed_and_its_launch_names_them(
    *, factory_home, library_api, page, code, anton_installed, harness,
):
    """End agent removed the writer's skill snapshot, which the engine's saved skill roots and an Anton turn read, so
    the reopen pins its agent's skills again, and its launch records the bundle an Anton turn verifies."""
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness=harness)
    snapshot = hosted_skill_runtime().snapshots / WRITER
    assert not snapshot.exists()
    answer = proposed(client=library_api, page=page, harness=harness)
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert composer_send(client=library_api, send_id=answer["send_id"]).status_code == 200
    _, digest = pinned_manifest(snapshot)
    assert launches(db_uri=db_uri)[-1].skill_bundle_digest == digest


def test_a_second_sends_reopen_goes_to_the_engine_writer_the_first_ones_reopen_brought_back(
    *, factory_home, library_api, page, code,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    first = proposed(client=library_api, page=page, harness="codex_engine")
    second = proposed(client=library_api, page=page, harness="codex_engine")
    for answer in (first, second):
        assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert composer_send(client=library_api, send_id=first["send_id"]).json()["delivered"] == "started"
    reopen = launches(db_uri=db_uri)[-1]
    # Code lets only a send whose go reopened the writer into the task End agent cancelled.
    waiting = EngineSubmission(launch_seq=reopen.seq, spans=[], tray_send_id=second["send_id"])
    assert not reopening_send(db_uri=db_uri, session_id=WRITER, submission=waiting)
    # The running writer's skills stay as its reopen pinned them.
    snapshot = hosted_skill_runtime().snapshots / WRITER
    pinned = {path.relative_to(snapshot): path.stat().st_mtime_ns for path in snapshot.rglob("*")}

    delivered = composer_send(client=library_api, send_id=second["send_id"])
    assert delivered.status_code == 200, delivered.text
    assert delivered.json()["delivered"] in ("started", "queued")
    assert len(launches(db_uri=db_uri)) == 2
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, second["reopen"]["ask_id"]).go_used_at is not None
    assert stored(db_uri=db_uri, send_id=second["send_id"]).state != "proposed"
    assert {path.relative_to(snapshot): path.stat().st_mtime_ns for path in snapshot.rglob("*")} == pinned


def test_the_composers_send_reopens_nothing_without_the_users_go(*, factory_home, library_api, page, code):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()["detail"]) == (409, "reopen_unavailable")
    assert len(launches(db_uri=db_uri)) == 1
    assert (stored(db_uri=db_uri, send_id=answer["send_id"]).state, row_state(db_uri=db_uri)) == ("proposed", "done")
    assert code.turns == []
    assert not (hosted_skill_runtime().snapshots / WRITER).exists()


def test_an_ended_anton_writer_reopens_with_the_send_queued_for_its_chat(
    *, factory_home, library_api, page, anton_installed,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="anton")
    answer = proposed(client=library_api, page=page, harness="anton")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    attempt_id = "ra_" + uuid4().hex
    reopened = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert reopened.status_code == 200, reopened.text
    handoff = reopened.json()
    assert (handoff["delivered"], handoff["anton_attempt_id"], handoff["conversation_id"]) == (
        "queued", attempt_id, WRITER,
    )
    assert "".join(part["text"] for part in handoff["parts"]).startswith(answer["send_id"] + ":")
    assert launches(db_uri=db_uri)[-1].data["relaunch"] == "reopen"
    assert row_state(db_uri=db_uri) != "done"
    waiting = stored(db_uri=db_uri, send_id=answer["send_id"])
    assert (waiting.state, waiting.release_attempt_id) == ("next_step", attempt_id)
    # The window lost that answer: the same Send gives its chat queue the same handoff again.
    replay = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert replay.status_code == 200 and replay.json() == handoff


def test_an_anton_go_waits_for_an_anton_that_can_run_it(*, factory_home, library_api, page, monkeypatch):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="anton")
    answer = proposed(client=library_api, page=page, harness="anton")

    def too_old() -> str:
        raise anton_launch.AntonTooOld(problem="too_old", installed="0.1.0")

    monkeypatch.setattr(anton_launch, "installed_anton_version", too_old)
    refused = give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"])
    assert (refused.status_code, refused.json()) == (
        409, {"detail": "anton_too_old", "problem": "too_old", "installed": "0.1.0"},
    )
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, answer["reopen"]["ask_id"]).state == "open"


def test_a_hosted_writers_send_reopens_only_through_desktop_main(*, factory_home, library_api, page):
    db_uri = factory_home.db_uri
    seq = launch(db_uri=db_uri, harness="codex_tab")
    spawn(db_uri=db_uri, expected_seq=seq)
    with write_transaction(db_uri=db_uri) as db:
        tab = db.get(FactoryHostedTab, WRITER)
        tab.pid, tab.closed_at = None, datetime.now(UTC)
        db.add(tab)
    end(db_uri=db_uri, harness="codex_tab")
    answer = proposed(client=library_api, page=page, harness="codex_tab")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()["detail"]) == (409, "reopen_unavailable")
    assert len(launches(db_uri=db_uri)) == 1


def test_an_engine_reopen_launch_opens_the_engines_next_event_window(*, factory_home, factory_work_item_project):
    """The reopened turn's Code events map onto the new launch (``engine_events.record_engine_boundary``)."""
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    agent = engine_task(code=CodingStore(factory_home.home / "coding"), project=factory_work_item_project)
    scope = launch_engine(db=factory_home, task=agent)
    append_event(db_uri=db_uri, event=events.SessionEnded(
        **scope, source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        page = write(db_uri=db_uri, session_id=agent.id, owner="user", project=factory_work_item_project)
        send_row = LibraryTraySendRow(
            send_id="snd_" + uuid4().hex, owner_user_id="user", project_id=factory_work_item_project,
            page_id=page.page_id, session_id=agent.id, agent_name="Engine", harness="codex_engine", state="proposed",
            inline=True, note_count=1, parts=[], spans=[], created_at=now, updated_at=now,
        )
        db.add(send_row)
        db.flush()
        record_reopen_launch_in_transaction(session=db, send=send_row)
    with read_transaction(db_uri=db_uri) as db:
        first, reopen = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == agent.id, FactoryEventRow.kind == "session.launching",
        ).order_by(col(FactoryEventRow.seq))).all()
        windows = {window.launch_seq: window for window in db.exec(select(EngineAdapterWindow).where(
            EngineAdapterWindow.session_id == agent.id))}
    assert reopen.data["relaunch"] == "reopen"
    assert windows[first.seq].through_seq is not None and windows[reopen.seq].through_seq is None
    (row,) = [row for row in read_factory_state(db_uri=db_uri).sessions if row.session_id == agent.id]
    assert row.state == "starting"
